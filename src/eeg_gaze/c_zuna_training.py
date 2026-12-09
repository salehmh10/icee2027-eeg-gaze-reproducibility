"""Explicit-start ZUNA adapter training, resumable at optimizer boundaries."""
from __future__ import annotations

from contextlib import contextmanager
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import signal
import statistics
import time

import numpy as np
import torch

from .c_generator_control import CoolingBudget, EarlyStopping, atomic_json
from .c_generator_training import _atomic_torch_save, _queue_lock, _sha, _read, _signature, _utc
from .c_zuna_data import CONFIG, COUNTS, PreparedRole, read_config, verify_cache
from .c_zuna_model import ASSET, VENDOR, WEIGHT_SHA, ConditionalZuna

CODE = (CONFIG, 'src/eeg_gaze/c_zuna_model.py', 'src/eeg_gaze/c_zuna_data.py',
        'src/eeg_gaze/c_zuna_training.py', 'scripts/c_58_zuna.py',
        'src/eeg_gaze/c_generator_control.py', 'src/eeg_gaze/c_generator_training.py')
UPSTREAM_FILES = ('src/zuna/inference/AY2l/lingua/lingua/transformer.py',
                  'src/zuna/inference/AY2l/lingua/lingua/probe.py',
                  'src/zuna/inference/AY2l/lingua/lingua/__init__.py',
                  'src/zuna/inference/AY2l/lingua/apps/__init__.py',
                  'src/zuna/inference/AY2l/lingua/apps/AY2latent_bci/__init__.py',
                  'src/zuna/inference/AY2l/lingua/apps/AY2latent_bci/xattn.py')


def verify_assets(root):
    root = Path(root)
    manifest = _read(root / ASSET / 'download_manifest.json')
    if manifest['weights_sha256'] != WEIGHT_SHA:
        raise ValueError('Wrong public checkpoint revision')
    for name, digest in manifest['files'].items():
        if _sha(root / ASSET / name) != digest:
            raise ValueError(f'Changed pretrained asset: {name}')
    for name in UPSTREAM_FILES:
        if _sha(root / VENDOR / name) != manifest['source_files'][name]:
            raise ValueError(f'Changed upstream implementation: {name}')
    return manifest


def binding(root, c):
    assets = verify_assets(root)
    data = verify_cache(root, c)
    return dict(config=c, code_sha256={p: _sha(root / p) for p in CODE},
        upstream_sha256={p: assets['source_files'][p] for p in UPSTREAM_FILES},
        pretrained_sha256=WEIGHT_SHA, data_manifest_sha256=_sha(root / c['cache'] / 'manifest.json'),
        source_archive_sha256=data['source_archive_sha256'], normalization_sha256=data['normalization_sha256'],
        subject_to_index=data['subject_to_index'],
        runtime={p: importlib.metadata.version(p) for p in ('torch', 'numpy', 'scipy', 'safetensors', 'mne')},
        python=__import__('sys').version,
        scope=dict(train_count=9656, validation_count=2051, inner_test_accessed=False,
                   outer_validation_accessed=False, outer_test_accessed=False,
                   automatic_generation=False, automatic_predictor_training=False))


def runtime(c):
    torch.set_num_threads(c['cpu_threads'])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA with bfloat16 support is required; no silent CPU fallback')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(c['seed'])
    torch.cuda.manual_seed_all(c['seed'])
    return torch.device('cuda:0')


@contextmanager
def autocast(device):
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        yield


def make_model(root, c, device):
    positions = np.load(root / c['cache'] / 'positions.npy', allow_pickle=False)
    return ConditionalZuna(root, c, positions).to(device)


def flow_batch(eeg, seed, sigma):
    rng = torch.Generator(device=eeg.device).manual_seed(int(seed))
    t = torch.rand(len(eeg), device=eeg.device, generator=rng)
    noise = torch.randn(eeg.shape, device=eeg.device, generator=rng) * sigma
    z = (1-t[:, None, None]) * eeg + t[:, None, None] * noise
    return z, t, noise-eeg


def flow_loss(model, batch, seed, c, device):
    eeg, xy, subjects = batch
    noisy, t, target = flow_batch(eeg, seed, c['noise_sigma'])
    with autocast(device):
        prediction = model(noisy, t, xy, subjects)
        loss = (prediction.float()-target).square().mean()
    return loss


def optimizer_for(model, c):
    fresh, existing = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (fresh if name.startswith('conditions.') or name.endswith(('.a', '.b')) else existing).append(p)
    return torch.optim.AdamW([
        dict(params=fresh, lr=c['adapter_learning_rate'], initial_lr=c['adapter_learning_rate']),
        dict(params=existing, lr=c['pretrained_modulation_learning_rate'], initial_lr=c['pretrained_modulation_learning_rate'])
    ], weight_decay=c['weight_decay'], foreach=False)


def apply_warmup(optimizer, updates, c):
    factor = min(1.0, (updates + 1) / max(1, c['warmup_optimizer_steps']))
    for group in optimizer.param_groups:
        group['lr'] = group['initial_lr'] * factor


def epoch_order(count, seed, epoch):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(count)


def finite_gradients(model):
    params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    return bool(params) and all(bool(torch.isfinite(p.grad).all()) for p in params)


def readiness(root):
    """Bounded forward/backward benchmark, NO optimizer.step and NO sampling."""
    root = Path(root).resolve()
    c = read_config(root)
    contract = binding(root, c)
    out = root / c['readiness']
    out.mkdir(parents=True, exist_ok=True)
    with _queue_lock(root / 'artifacts/c_zuna_gpu_lock'):
        device = runtime(c)
        model = make_model(root, c, device)
        train = PreparedRole(root, c, 'train')
        batch = train.batch(np.arange(c['batch_size']), device)
        before = _signature({k: _tensor_digest(v) for k, v in model.trainable_state().items()})
        # Reserve optimizer moment storage without performing an optimization step.
        moments = [torch.zeros_like(p) for p in model.parameters() if p.requires_grad for _ in range(2)]
        torch.cuda.reset_peak_memory_stats()
        times = []
        model.train()
        for i in range(6):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            loss = flow_loss(model, batch, c['seed'] + i, c, device)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite readiness loss')
            loss.backward()
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            if not finite_gradients(model):
                raise RuntimeError('Missing or nonfinite gradients')
            if i >= 2:
                times.append(elapsed)
            print(f'Readiness forward/backward {i+1}/6: {elapsed:.3f}s, loss={loss.item():.6f}; optimizer updates=0', flush=True)
        grads = {name: float(p.grad.float().norm()) for name, p in model.named_parameters()
                 if name in ('conditions.gaze.2.weight', 'conditions.subject.weight',
                             'decoder.layers.0.cross_attention.wq.b') and p.grad is not None}
        if not all(value > 0 and math.isfinite(value) for value in grads.values()) or len(grads) != 3:
            raise RuntimeError('Gaze, identity or LoRA gradient path is disconnected')
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        model.zero_grad(set_to_none=True)
        del moments
        after = _signature({k: _tensor_digest(v) for k, v in model.trainable_state().items()})
        if before != after:
            raise RuntimeError('Readiness unexpectedly modified trainable parameters')
        model.eval()
        forward_times = []
        with torch.no_grad():
            for i in range(6):
                torch.cuda.synchronize()
                start = time.perf_counter()
                loss = flow_loss(model, batch, c['validation_seed'], c, device)
                torch.cuda.synchronize()
                if i >= 2:
                    forward_times.append(time.perf_counter()-start)
        train_seconds = statistics.median(times) / c['batch_size']
        forward_seconds = statistics.median(forward_times) / c['batch_size']
        per_epoch = 9656 * train_seconds + 2051 * forward_seconds
        estimates = {str(n): dict(active_hours=per_epoch*n/3600,
                       wall_hours_with_rest_and_15_to_40pct_overhead=[per_epoch*n/3600*7/6*1.15,
                                                                   per_epoch*n/3600*7/6*1.40])
                     for n in (5, 10, c['max_epochs'])}
        result = dict(status='passed', contract_signature=_signature(contract), created_at_utc=_utc(),
            contract=contract, gpu=torch.cuda.get_device_name(device), parameters=model.parameter_summary(),
            optimizer_updates=0, parameters_unchanged=True, generated_samples=0,
            train_examples_read=c['batch_size'], validation_examples_read=0, test_accessed=False,
            training_forward_backward_seconds=times, evaluation_forward_seconds=forward_times,
            train_seconds_per_example=train_seconds, forward_seconds_per_example=forward_seconds,
            peak_allocated_bytes_with_reserved_optimizer_moments=peak, peak_reserved_bytes=reserved,
            total_vram_bytes=torch.cuda.get_device_properties(device).total_memory,
            condition_gradient_norms=grads, estimated_training=estimates,
            estimate_limits='Six repeated TRAIN-batch probes, no optimizer step; initialization/real epoch IO/thermal sustained speed not measured; range adds 15-40 percent overhead and hourly cooling.')
        atomic_json(out / 'readiness.json', result)
        print(json.dumps({k: result[k] for k in ('status', 'parameters', 'train_seconds_per_example',
              'forward_seconds_per_example', 'peak_allocated_bytes_with_reserved_optimizer_moments',
              'estimated_training', 'optimizer_updates')}), flush=True)
        return result


def _tensor_digest(t):
    import hashlib
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def train(root):
    root = Path(root).resolve()
    c = read_config(root)
    contract = binding(root, c)
    signature = _signature(contract)
    ready = _read(root / c['readiness'] / 'readiness.json')
    if ready['status'] != 'passed' or ready['contract_signature'] != signature:
        raise ValueError('A passing readiness report for the current code/config/assets is required')
    output = root / c['output']
    with _queue_lock(root / 'artifacts/c_zuna_gpu_lock'), _queue_lock(output):
        manifest = output / 'manifest.json'
        if manifest.exists():
            if _read(manifest)['signature'] != signature:
                raise ValueError('Existing run is bound to different code/config/data; use a new version')
        else:
            if any(p.name != 'queue.lock' for p in output.iterdir()):
                raise ValueError('Unbound output directory is not empty')
            for relative in CODE:
                target = output / 'source_snapshot' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / relative, target)
            atomic_json(manifest, dict(signature=signature, contract=contract, created_at_utc=_utc()))
        if (output / 'result.json').exists():
            print('This run is complete; no training restarted.', flush=True)
            return _read(output / 'result.json')
        device = runtime(c)
        model = make_model(root, c, device)
        optimizer = optimizer_for(model, c)
        training, validation = PreparedRole(root, c, 'train'), PreparedRole(root, c, 'validation')
        state = dict(epoch=1, cursor=0, optimizer_updates=0, train_loss_sum=0., train_count=0,
                     history=[], stopping=EarlyStopping(c['max_epochs'], c['min_epochs'], c['patience']).state_dict())
        latest = output / 'latest.pt'
        if latest.exists():
            saved = torch.load(latest, map_location='cpu', weights_only=True)
            if saved['signature'] != signature:
                raise ValueError('Resume checkpoint signature differs')
            model.load_trainable_state(saved['adapters'])
            optimizer.load_state_dict(saved['optimizer'])
            state = saved['state']
            del saved
            print(f'Resuming epoch {state["epoch"]}, next TRAIN row {state["cursor"]}.', flush=True)
        stopping = EarlyStopping.from_state_dict(state['stopping'])
        stopped = [False]
        old_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, lambda *_: stopped.__setitem__(0, True))
        cooling = CoolingBudget(output / 'cooling.json', c['work_seconds'], c['rest_seconds'],
                                cancelled=lambda: stopped[0])
        last_save = last_log = cooling.snapshot()['total_work_seconds']

        def save():
            nonlocal last_save
            state['stopping'] = stopping.state_dict()
            _atomic_torch_save(latest, dict(signature=signature, adapters=model.trainable_state(),
                                            optimizer=optimizer.state_dict(), state=state))
            atomic_json(output / 'history.json', state['history'])
            atomic_json(output / 'progress.json', dict(signature=signature, epoch=state['epoch'],
                next_training_row=state['cursor'], optimizer_updates=state['optimizer_updates'],
                stopping=state['stopping'], updated_at_utc=_utc()))
            cooling.flush()
            last_save = cooling.snapshot()['total_work_seconds']

        def boundary():
            nonlocal last_log
            if stopped[0]:
                raise KeyboardInterrupt
            cooling.check(before_rest=save)
            active = cooling.snapshot()['total_work_seconds']
            if active-last_save >= c['checkpoint_active_seconds']:
                save()
            if active-last_log >= c['log_active_seconds']:
                mean = state['train_loss_sum']/max(1, state['train_count'])
                print(f'Epoch {state["epoch"]}/{c["max_epochs"]}, TRAIN {state["cursor"]}/{len(training)}, '
                      f'updates={state["optimizer_updates"]}, flow MSE={mean:.6f}', flush=True)
                last_log = active

        try:
            if not latest.exists():
                save()
            # A checkpoint can be saved after stopping.observe and before result.json.
            reason = ('max_epochs' if stopping.epoch >= c['max_epochs'] else
                      'patience' if stopping.epoch > c['min_epochs'] and stopping.bad_epochs >= c['patience'] else None)
            while reason is None:
                model.train()
                order = epoch_order(len(training), c['shuffle_seed'], state['epoch'])
                while state['cursor'] < len(order):
                    boundary()
                    begin = state['cursor']
                    end = min(begin+c['batch_size']*c['accumulation_steps'], len(order))
                    optimizer.zero_grad(set_to_none=True)
                    apply_warmup(optimizer, state['optimizer_updates'], c)
                    group_loss = 0.0
                    for cursor in range(begin, end, c['batch_size']):
                        selected = order[cursor:min(cursor+c['batch_size'], end)]
                        batch = training.batch(selected, device)
                        loss = flow_loss(model, batch, c['seed'] + state['epoch']*1000000 + cursor, c, device)
                        if not torch.isfinite(loss):
                            raise RuntimeError('Nonfinite training loss; no optimizer update applied')
                        (loss * len(selected)/(end-begin)).backward()
                        group_loss += float(loss.detach())*len(selected)
                    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                         c['gradient_clip_norm'], error_if_nonfinite=True)
                    optimizer.step()
                    # Signals only request cancellation; state is committed before honoring them.
                    state['cursor'] = end
                    state['optimizer_updates'] += 1
                    state['train_loss_sum'] += group_loss
                    state['train_count'] += end-begin
                save()
                model.eval()
                val_sum = 0.0
                with torch.no_grad():
                    for cursor in range(0, len(validation), c['validation_batch_size']):
                        boundary()
                        selected = np.arange(cursor, min(cursor+c['validation_batch_size'], len(validation)))
                        loss = flow_loss(model, validation.batch(selected, device),
                                         c['validation_seed']+cursor, c, device)
                        if not torch.isfinite(loss):
                            raise RuntimeError('Nonfinite validation loss')
                        val_sum += float(loss)*len(selected)
                val_loss = val_sum/len(validation)
                decision = stopping.observe(state['epoch'], val_loss)
                record = dict(epoch=state['epoch'], train_flow_mse=state['train_loss_sum']/state['train_count'],
                    validation_flow_mse=val_loss, optimizer_updates=state['optimizer_updates'],
                    total_active_seconds=cooling.snapshot()['total_work_seconds'], **decision)
                state['history'].append(record)
                if decision['improved']:
                    _atomic_torch_save(output / 'best_flow.pt', dict(signature=signature,
                        epoch=state['epoch'], validation_flow_mse=val_loss, adapters=model.trainable_state()))
                print(json.dumps(record), flush=True)
                state['epoch'] += 1
                state['cursor'], state['train_count'], state['train_loss_sum'] = 0, 0, 0.0
                reason = decision['reason']
                save()
            result = dict(status='completed', signature=signature, stop_reason=reason,
                completed_epochs=stopping.epoch, best_flow_epoch=stopping.best_epoch,
                best_validation_flow_mse=stopping.best_loss, optimizer_updates=state['optimizer_updates'],
                generated_samples=0, inner_test_accessed=False, outer_test_accessed=False,
                outer_validation_accessed=False, finished_at_utc=_utc(),
                checkpoint_note='Adapter weights require the pinned public decoder; best_flow is not a scientific quality/utility winner.',
                files_sha256={n: _sha(output / n) for n in ('latest.pt', 'best_flow.pt', 'history.json')})
            atomic_json(output / 'result.json', result)
            return result
        except KeyboardInterrupt:
            save()
            print('Stopped safely. Run the same command to resume at the saved optimizer boundary.', flush=True)
            return dict(status='paused', epoch=state['epoch'], cursor=state['cursor'])
        finally:
            cooling.finish()
            signal.signal(signal.SIGINT, old_handler)


def preflight(root):
    root = Path(root).resolve()
    c = read_config(root)
    contract = binding(root, c)
    ready = _read(root / c['readiness'] / 'readiness.json')
    if ready['status'] != 'passed' or ready['contract_signature'] != _signature(contract):
        raise ValueError('Readiness is absent or stale')
    if shutil.disk_usage(root).free < 2 * 1024**3:
        raise RuntimeError('At least 2 GiB free space is required for adapter checkpoints')
    return dict(status='ready_to_start', output=str(root / c['output']), counts=COUNTS,
                estimated_training=ready['estimated_training'], training_started=False,
                contract_signature=_signature(contract))
