"""Resumable C training queue. Import never opens EEG or starts training.

The frozen pilot/normalization/model sources are reused unchanged. Only inner
TRAIN and inner VALIDATION are permitted. No predictor, test or bulk generation
is executed. All artifacts live in artifacts/c_generator_training_v1.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import time

from .c_generator_control import EarlyStopping, CoolingBudget, atomic_json


CODE_FILES = (
    'src/eeg_gaze/c_generator_training.py', 'src/eeg_gaze/c_generator_control.py',
    'src/eeg_gaze/c_generator_training_data.py', 'src/eeg_gaze/c_generator_quality.py',
    'src/eeg_gaze/c_generator_models.py', 'src/eeg_gaze/c_generator_pilot.py',
    'src/eeg_gaze/c_generator_data.py', 'src/eeg_gaze/development_data.py',
    'src/eeg_gaze/data/io.py', 'scripts/c_03_train_generators.py',
    'configs/c_generator_training_v1.json', 'configs/c_generator_pilot_v1.json',
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def _utc():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _queue_lock(directory):
    """OS-held lock is released on process death; no stale-lock deletion."""
    directory.mkdir(parents=True, exist_ok=True)
    handle = (directory / 'queue.lock').open('a+b')
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        handle.close()
        raise RuntimeError('Another C training queue holds the lock; do not start a second copy.')
    try:
        yield
    finally:
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def _atomic_torch_save(path, payload):
    import torch
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _cpu_weights(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _rng_state():
    import numpy as np
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def _restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def _config(root):
    config = _read(root / 'configs/c_generator_training_v1.json')
    _require(config['schema_version'] == 1 and config['models_in_order'] == ['g1', 'g2', 'g3'],
             'Unsupported training queue')
    _require((config['max_epochs'], config['min_epochs'], config['patience']) == (100, 30, 10)
             and config['min_delta'] == 0.0, 'Approved 100/30/10 policy changed')
    _require((config['work_seconds'], config['rest_seconds']) == (3600, 600),
             'Approved hourly cooling policy changed')
    _require(config['batch_size'] == config['validation_batch_size'] == 4 and
             config['precision'] == 'float16' and config['learning_rate_schedule'] == 'constant',
             'Unsupported training settings')
    _require(config['amp_initial_scale'] == 128.0 and
             config['amp_growth_interval'] > config['max_epochs'] * math.ceil(9656 / config['batch_size']),
             'AMP scale must remain fixed across the approved training budget')
    _require(config['quality']['epochs'] == list(range(10, 101, 10)) and
             config['quality']['panel_count'] == 100 and
             config['quality']['sampling_steps'] == 100, 'Quality contract changed')
    model_config = _read(root / config['model_config_path'])
    from .c_generator_pilot import _settings
    _settings(model_config, {})  # Validate the shared diffusion objective, no execution.
    return config, model_config


def _contract(root, config, model_config, spec):
    from .c_generator_pilot import _runtime_identity
    norm = root / 'artifacts/c_generator_normalization_v1'
    return dict(schema_version=1, config=config, architectures=model_config['models'],
                diffusion=model_config['diffusion'], geometry=model_config['geometry'],
                runtime=_runtime_identity('cuda'), code_sha256={p: _sha(root / p) for p in CODE_FILES},
                split_input_sha256=spec.input_sha256, source_archive_sha256=spec.archive_sha256,
                normalization_sha256=_sha(norm / 'normalization.json'),
                normalization_manifest_sha256=_sha(norm / 'manifest.json'))


def _bind_manifest(root, output, contract):
    path = output / 'manifest.json'
    signature = _signature(contract)
    if path.exists():
        saved = _read(path)
        _require(saved['signature'] == signature and saved['contract'] == contract,
                 'Existing training run binds different code/config/data/hardware. '
                 'Preserve it; no silent restart or overwrite.')
    else:
        _require(not any((output / name).exists() for name in ('g1', 'g2', 'g3')),
                 'Model output exists without a manifest')
        for relative in CODE_FILES:
            destination = output / 'source_snapshot' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, destination)
        atomic_json(path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
    return signature


def _check_current_files(root, contract):
    _require(all(_sha(root / relative) == digest for relative, digest in contract['code_sha256'].items()),
             'Training source/config changed during execution')


def _tensor_batch(view, positions, device):
    import numpy as np
    import torch
    batch = view.get_batch(positions)
    tensors = [torch.from_numpy(np.ascontiguousarray(batch[key])).to(device)
               for key in ('eeg', 'xy', 'subject_index')]
    return tensors


def _validation(model, data, alpha_bar, config, device, boundary):
    import torch
    # Private CPU generator: identical cases/noise across epochs and models,
    # without consuming the training RNG stream. Never an optimizer update.
    generator = torch.Generator(device='cpu').manual_seed(config['validation_seed'])
    total, count = 0.0, 0
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(data), config['validation_batch_size']):
            positions = range(start, min(len(data), start + config['validation_batch_size']))
            eeg, gaze, subjects = _tensor_batch(data, positions, device)
            t = torch.randint(0, 1000, (len(eeg),), generator=generator).to(device)
            noise = torch.randn(eeg.shape, generator=generator).to(device)
            a, s = alpha_bar[t].sqrt().view(-1, 1, 1), (1 - alpha_bar[t]).sqrt().view(-1, 1, 1)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                prediction = model(a * eeg + s * noise, t, gaze, subjects)
            loss = (prediction.float() - (a * noise - s * eeg)).square().mean()
            value = float(loss.item())
            _require(math.isfinite(value), 'Nonfinite validation loss')
            total += value * len(eeg)
            count += len(eeg)
            torch.cuda.synchronize()
            boundary()
    _require(count == len(data), 'Incomplete validation pass')
    return total / count


def _quality(model, epoch, panel, data, alpha_bar, config, device, destination,
             signature, boundary):
    from .c_generator_quality import evaluate_quality
    import torch
    directory = destination / 'quality'
    directory.mkdir(exist_ok=True)
    path = directory / f'epoch_{epoch:03d}.json'
    panel_source_indices = data.validation.source_indices[panel].tolist()
    sampling_identity = dict(method='ddim_velocity', eta=0.0,
                             steps=config['quality']['sampling_steps'],
                             noise_seed=config['quality']['sampling_seed'],
                             batch_size=config['batch_size'], precision='float32',
                             signal_clipping=False,
                             reference='https://arxiv.org/abs/2010.02502')
    if path.exists():
        previous = _read(path)
        _require(previous['signature'] == signature and previous['epoch'] == epoch
                 and previous['source_indices'] == panel_source_indices
                 and previous['metrics']['sampling'] == sampling_identity,
                 'Quality report identity, fixed panel or sampling protocol mismatch')
        return previous
    print(f'Quality diagnostic: {destination.name}, epoch {epoch}, 100 fixed validation cases.', flush=True)
    batch = data.validation.get_batch(panel)
    def safe_boundary():
        torch.cuda.synchronize()
        boundary()
    metrics = evaluate_quality(
        model, alpha_bar=alpha_bar, real_eeg=batch['eeg'], gaze=batch['xy'],
        subjects=batch['subject_index'], normalization=data.normalization,
        device=device, batch_size=config['batch_size'],
        seed=config['quality']['sampling_seed'], sampling_steps=config['quality']['sampling_steps'],
        cooling=safe_boundary)
    report = dict(signature=signature, epoch=epoch, created_at_utc=_utc(),
                  source_indices=batch['source_index'].tolist(), metrics=metrics,
                  interpretation=config['quality']['purpose'])
    atomic_json(path, report)
    print(f'Quality report saved: {path}', flush=True)
    return report


def _train_one(root, output, model_name, data, panel, config, architecture_config,
               signature, cooling, cancelled, contract):
    import numpy as np
    import torch
    from .c_generator_models import build_generator
    from .c_generator_pilot import _geometry, cosine_alpha_bar

    destination = output / model_name
    destination.mkdir(exist_ok=True)
    result_path = destination / 'result.json'
    if result_path.exists():
        previous = _read(result_path)
        _require(previous['signature'] == signature and previous['status'] == 'completed',
                 'Invalid completed training result')
        for name, digest in previous['checkpoint_sha256'].items():
            _require(_sha(destination / name) == digest, f'Completed checkpoint changed: {name}')
        artifact_paths = sorted((destination / 'quality').glob('epoch_*.json'))
        artifact_paths += sorted(destination.glob('milestone_epoch_*.pt'))
        current_names = {path.relative_to(destination).as_posix() for path in artifact_paths}
        _require(current_names == set(previous['artifact_sha256']),
                 'Completed quality/milestone artifact set changed')
        for name, digest in previous['artifact_sha256'].items():
            _require(_sha(destination / name) == digest, f'Completed quality/milestone artifact changed: {name}')
        print(f'{model_name}: already complete; no training repeated.', flush=True)
        return previous
    device = torch.device('cuda')
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    coordinates = None
    if architecture_config['models'][model_name].get('use_geometry'):
        points, _ = _geometry(root, architecture_config['geometry'])
        coordinates = torch.as_tensor(points, dtype=torch.float32)
    model = build_generator(model_name, len(data.spec.subject_to_index),
                            architecture_config['models'][model_name],
                            electrode_coordinates=coordinates).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                 weight_decay=config['weight_decay'])
    # Keep the scale proven by the pilot: automatic doubling every 2,000
    # steps would turn expected AMP overflow/backoff into a fail-fast error.
    # This interval exceeds the entire 100-epoch budget; no hidden retries.
    scaler = torch.amp.GradScaler('cuda', init_scale=config['amp_initial_scale'],
                                  growth_interval=config['amp_growth_interval'])
    alpha_bar = cosine_alpha_bar(device)
    torch.manual_seed(config['seed'] + 1)
    torch.cuda.manual_seed_all(config['seed'] + 1)
    latest = destination / 'latest.pt'
    state = dict(signature=signature, model_name=model_name, phase='training', current_epoch=1,
                 cursor=0, train_loss_sum=0.0, train_samples=0, optimizer_updates=0,
                 epoch_active_seconds=0.0, history=[], stopping=EarlyStopping().state_dict(),
                 best_weights=None, stop_reason=None, created_at_utc=_utc())
    if latest.exists():
        # Only locally produced checkpoints inside this dedicated run are loaded.
        saved = torch.load(latest, map_location='cpu', weights_only=False)
        _require(saved['state']['signature'] == signature and saved['state']['model_name'] == model_name,
                 'Checkpoint belongs to another experiment')
        state = saved['state']
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        _restore_rng(saved['rng'])
        del saved
        print(f'{model_name}: resumed phase={state["phase"]}, epoch={state["current_epoch"]}, '
              f'next training row={state["cursor"]}.', flush=True)
    stopping = EarlyStopping.from_state_dict(state['stopping'])
    last_save_work = cooling.snapshot()['total_work_seconds']
    checkpoint_safe = True

    def save():
        nonlocal last_save_work
        torch.cuda.synchronize()
        state['stopping'] = stopping.state_dict()
        _atomic_torch_save(latest, dict(state=state, model=model.state_dict(),
                                       optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                       rng=_rng_state()))
        atomic_json(destination / 'progress.json', dict(
            signature=signature, model=model_name, phase=state['phase'],
            current_epoch=state['current_epoch'], next_training_row=state['cursor'],
            optimizer_updates=state['optimizer_updates'], stopping=state['stopping'], updated_at_utc=_utc()))
        atomic_json(destination / 'history.json', state['history'])
        last_save_work = cooling.snapshot()['total_work_seconds']
        cooling.flush()

    def boundary(save_allowed=True):
        if cancelled():
            raise KeyboardInterrupt
        cooling.check(before_rest=save if save_allowed else None)
        if save_allowed and cooling.snapshot()['total_work_seconds'] - last_save_work >= config['checkpoint_active_seconds']:
            save()

    try:
        if not latest.exists():
            save()
        while state['phase'] != 'finished':
            epoch = state['current_epoch']
            if state['phase'] == 'training':
                model.train()
                order = np.random.default_rng(config['shuffle_seed'] + epoch).permutation(len(data.train))
                while state['cursor'] < len(order):
                    boundary()
                    tick = time.perf_counter()
                    chosen = order[state['cursor']:state['cursor'] + config['batch_size']]
                    eeg, gaze, subjects = _tensor_batch(data.train, chosen, device)
                    checkpoint_safe = False
                    optimizer.zero_grad(set_to_none=True)
                    t = torch.randint(0, 1000, (len(eeg),), device=device)
                    noise = torch.randn_like(eeg)
                    a, s = alpha_bar[t].sqrt().view(-1, 1, 1), (1 - alpha_bar[t]).sqrt().view(-1, 1, 1)
                    with torch.autocast(device_type='cuda', dtype=torch.float16):
                        prediction = model(a * eeg + s * noise, t, gaze, subjects)
                    loss = (prediction.float() - (a * noise - s * eeg)).square().mean()
                    value = float(loss.item())
                    _require(math.isfinite(value), 'Nonfinite training loss; stopped without retry')
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'],
                                                         error_if_nonfinite=True)
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    _require(scaler.get_scale() >= previous_scale, 'AMP skipped an update; stopped without hidden retries')
                    torch.cuda.synchronize()
                    state['cursor'] += len(eeg)
                    state['train_loss_sum'] += value * len(eeg)
                    state['train_samples'] += len(eeg)
                    state['optimizer_updates'] += 1
                    state['epoch_active_seconds'] += time.perf_counter() - tick
                    checkpoint_safe = True
                    del loss, prediction, noise, grad
                    if state['cursor'] % 1000 == 0:
                        print(f'{model_name} epoch {epoch}/100: {state["cursor"]}/{len(order)} training rows', flush=True)
                    boundary()
                _require(state['train_samples'] == len(data.train), 'Training epoch coverage mismatch')
                state['phase'] = 'validation'
                save()
            if state['phase'] == 'validation':
                val = _validation(model, data.validation, alpha_bar, config, device, boundary)
                decision = stopping.observe(epoch, val)
                if decision['improved']:
                    state['best_weights'] = _cpu_weights(model)
                state['history'].append(dict(
                    epoch=epoch, training_velocity_mse=state['train_loss_sum'] / state['train_samples'],
                    validation_velocity_mse=val, training_active_seconds=state['epoch_active_seconds'],
                    optimizer_updates=state['optimizer_updates'], **decision))
                state['stop_reason'] = decision['reason']
                state['phase'] = 'quality'
                print(f'{model_name} epoch {epoch}/100 | train={state["history"][-1]["training_velocity_mse"]:.6f} '
                      f'val={val:.6f} best={stopping.best_loss:.6f} at {stopping.best_epoch} '
                      f'| patience={stopping.bad_epochs}/10 (counting after 30)', flush=True)
                save()
            if state['phase'] == 'quality':
                if epoch in config['quality']['epochs'] or state['stop_reason']:
                    checkpoint = destination / f'milestone_epoch_{epoch:03d}.pt'
                    if not checkpoint.exists():
                        _atomic_torch_save(checkpoint, dict(signature=signature, epoch=epoch,
                                                          model=_cpu_weights(model)))
                    _quality(model, epoch, panel, data, alpha_bar, config, device,
                             destination, signature, boundary)
                _check_current_files(root, contract)
                if state['stop_reason']:
                    state['phase'] = 'final_quality'
                else:
                    state.update(phase='training', current_epoch=epoch + 1, cursor=0,
                                 train_loss_sum=0.0, train_samples=0, epoch_active_seconds=0.0)
                save()
            if state['phase'] == 'final_quality':
                # Save the resume state before temporarily loading the best weights.
                # Cooling/interrupts here must never save that model with the final optimizer.
                save()
                best_path = destination / 'best_denoising.pt'
                _atomic_torch_save(best_path, dict(signature=signature, epoch=stopping.best_epoch,
                                                 validation_velocity_mse=stopping.best_loss,
                                                 model=state['best_weights']))
                terminal_weights = _cpu_weights(model)
                checkpoint_safe = False
                try:
                    model.load_state_dict(state['best_weights'])
                    _quality(model, stopping.best_epoch, panel, data, alpha_bar, config, device,
                             destination, signature, lambda: boundary(False))
                finally:
                    model.load_state_dict(terminal_weights)
                    checkpoint_safe = True
                    del terminal_weights
                state['phase'] = 'finished'
                save()
        _check_current_files(root, contract)
        artifact_paths = sorted((destination / 'quality').glob('epoch_*.json'))
        artifact_paths += sorted(destination.glob('milestone_epoch_*.pt'))
        result = dict(signature=signature, status='completed', model=model_name,
                      completed_epochs=stopping.epoch, stop_reason=state['stop_reason'],
                      best_denoising_epoch=stopping.best_epoch, best_validation_velocity_mse=stopping.best_loss,
                      optimizer_updates=state['optimizer_updates'], history=state['history'],
                      quality_reports=sorted(p.name for p in (destination / 'quality').glob('epoch_*.json')),
                      scientific_quality_selection_performed=False, inner_test_accessed=False,
                      outer_validation_accessed=False, outer_test_accessed=False,
                      predictors_trained=False, bulk_generation_performed=False,
                      checkpoint_sha256={name: _sha(destination / name) for name in ('latest.pt', 'best_denoising.pt')},
                      artifact_sha256={path.relative_to(destination).as_posix(): _sha(path)
                                       for path in artifact_paths},
                      finished_at_utc=_utc())
        atomic_json(result_path, result)
        print(f'{model_name} completed at epoch {stopping.epoch}; best denoising epoch={stopping.best_epoch}.', flush=True)
        return result
    except KeyboardInterrupt:
        if checkpoint_safe:
            save()
        print(f'{model_name}: interrupted safely; rerun the same command to resume.', flush=True)
        raise
    except BaseException as exc:
        atomic_json(destination / 'failure.json', dict(signature=signature, type=type(exc).__name__,
                    message=str(exc), failed_at_utc=_utc(), resume_from='latest.pt',
                    automatic_retry=False))
        raise


def run_training_queue(root):
    import torch
    from .c_generator_data import load_generator_split, load_normalization
    from .c_generator_training_data import open_training_data
    root = Path(root).resolve()
    config, architecture_config = _config(root)
    output = root / 'artifacts/c_generator_training_v1'
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(), 'Unsafe training output')
    _require(torch.cuda.is_available(), 'CUDA is required; no CPU fallback')
    torch.set_num_threads(config['cpu_threads'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    requested_stop = [False]
    def request_stop(signum, frame):
        requested_stop[0] = True
        print('Stop requested; finishing the current safe operation and saving.', flush=True)
    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        with _queue_lock(output):
            spec = load_generator_split(root)
            load_normalization(root, root / 'artifacts/c_generator_normalization_v1')
            contract = _contract(root, config, architecture_config, spec)
            signature = _bind_manifest(root, output, contract)
            summary_path = output / 'summary.json'
            if summary_path.exists():
                previous = _read(summary_path)
                _require(previous['signature'] == signature and previous['status'] == 'completed',
                         'Completed queue summary does not match this experiment')
                _require(all((output / name / 'result.json').exists() for name in config['models_in_order']),
                         'Completed queue is missing a model result')
                # _train_one's completed branch only verifies saved files. No
                # source maps, model construction, cooling or repeated work.
                results = [_train_one(root, output, name, None, None, config, architecture_config,
                                      signature, None, lambda: requested_stop[0], contract)
                           for name in config['models_in_order']]
                _require(previous['models'] == results, 'Completed queue summary changed')
                print(f'All three generators already complete: {summary_path}', flush=True)
                return previous
            cooling = CoolingBudget(output / 'cooling.json', config['work_seconds'], config['rest_seconds'],
                                    cancelled=lambda: requested_stop[0])
            try:
                cooling.check()  # Finish a pending rest before constructing/using a model.
                with open_training_data(root) as data:
                    panel = data.choose_quality_positions(count=config['quality']['panel_count'],
                                                          seed=config['quality']['panel_seed'])
                    panel_info = dict(signature=signature, validation_positions=panel.tolist(),
                                      source_indices=data.validation.source_indices[panel].tolist(),
                                      subjects=data.validation.subject_indices[panel].tolist(),
                                      stimulus_indices=data.validation.stimulus_indices[panel].tolist(),
                                      conditioning='actual measured xy, normalized by inner TRAIN statistics')
                    panel_path = output / 'quality_panel.json'
                    if panel_path.exists():
                        _require(_read(panel_path) == panel_info, 'Fixed quality panel changed')
                    else:
                        atomic_json(panel_path, panel_info)
                    results = []
                    for model_name in config['models_in_order']:
                        cooling.check()
                        results.append(_train_one(root, output, model_name, data, panel, config,
                                                 architecture_config, signature, cooling,
                                                 lambda: requested_stop[0], contract))
                        torch.cuda.empty_cache()
                    cooling.finish()
                    atomic_json(output / 'summary.json', dict(signature=signature, status='completed',
                                finished_at_utc=_utc(), models=results, cooling=cooling.snapshot(),
                                note='Best checkpoints use denoising validation; fidelity reports are descriptive.'))
                    print(f'All three generators completed: {output / "summary.json"}', flush=True)
            finally:
                cooling.flush()
    finally:
        signal.signal(signal.SIGINT, previous_handler)
