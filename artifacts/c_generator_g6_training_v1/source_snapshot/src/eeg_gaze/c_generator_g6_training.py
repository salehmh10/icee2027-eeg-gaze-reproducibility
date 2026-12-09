"""G6-only fresh flow training on the frozen Phase C split.

Adapted batch-boundary state machine from G5; original files are immutable.
Separate checkpointed auxiliary RNG, TRAIN-only feature scaling, periodic
independent-noise feature energy score, persistent 3600/600 cooling budget.
Main training runs only through the explicitly requested manual entry point.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import random
import shutil
import signal
import statistics
import time

import numpy as np

from .c_generator_control import CoolingBudget, EarlyStopping, atomic_json
from .c_generator_training import (
    _atomic_torch_save, _check_current_files, _cpu_weights, _queue_lock,
    _read, _require, _sha, _signature, _tensor_batch, _utc,
)
from .c_generator_g5_training import CODE_FILES as PARENT_CODE_FILES

CONFIG = 'configs/c_generator_g6_training_v1.json'
OUTPUT = 'artifacts/c_generator_g6_training_v1'
CODE_FILES = tuple(PARENT_CODE_FILES) + (
    CONFIG, 'scripts/c_22_train_g6.py',
    'src/eeg_gaze/c_generator_g6_model.py',
    'src/eeg_gaze/c_generator_g6_distribution.py',
    'src/eeg_gaze/c_generator_g6_training.py',
)


def _config(root):
    c = _read(root / CONFIG)
    _require(c['schema_version'] == 1 and c['models_in_order'] == ['g6'],
             'Expected single G6 queue')
    _require((c['max_epochs'], c['min_epochs'], c['patience'], c['min_delta']) == (100, 30, 10, 0.0),
             'Expected approved 100/30/10 stopping policy')
    _require((c['work_seconds'], c['rest_seconds']) == (3600, 600), 'Expected hourly ten-minute rest')
    _require(c['batch_size'] == c['validation_batch_size'] == 4 and c['precision'] == 'float16',
             'Expected batch four and mixed precision')
    _require(c['learning_rate_schedule'] == 'constant' and c['architecture']['dropout'] == 0.0,
             'Common random streams require the declared constant/dropout-free policy')
    _require(c['monitor'] == 'inner_validation_fixed_noise_flow_mse', 'Unsupported stopping monitor')
    _require(c['flow'] == dict(path='x_t=(1-t)*noise+t*data', target='data-noise',
        time_distribution='uniform_0_1_shared_within_training_batch',
        noise='independent_standard_normal_per_row', loss='unweighted_flow_velocity_mse',
        sampling='explicit_euler_noise_to_data', signal_clipping=False), 'Unsupported flow objective')
    _require(c['quality']['epochs'] == list(range(10, 101, 10)) and
             c['quality']['panel_count'] == 100 and c['quality']['sampling_steps'] == 50,
             'Unexpected diagnostic budget')
    _require(c['distribution']['reference_role'] == 'frozen_inner_train_only', 'References must use TRAIN only')
    for key in ('learning_rate', 'weight_decay', 'gradient_clip_norm', 'amp_initial_scale'):
        _require(math.isfinite(c[key]) and c[key] > 0, f'Invalid {key}')
    _require(c['amp_growth_interval'] > 100 * math.ceil(9656 / 4), 'Unexpected AMP growth')
    d = c['distribution']
    _require(d['objective'] == 'conditional_feature_energy_score_two_independent_rollouts', 'Unexpected objective')
    _require(d['weight_definition'] == 'weight on auxiliary batches; average coefficient weight/every_batches',
             'Sparse auxiliary weight semantics changed')
    _require(d['feature_scale_floor'] == .05, 'Feature scaling floor differs')
    for key in ('ramp_epochs', 'every_batches', 'rollout_steps', 'reference_batch_size'):
        _require(type(d[key]) is int and d[key] > 0, f'Invalid distribution {key}')
    _require(type(d['warmup_epochs']) is int and d['warmup_epochs'] >= 0 and
             math.isfinite(d['weight']) and d['weight'] > 0, 'Invalid auxiliary schedule')
    expected = dict(channels=128, time_samples=500, width=192, depth=6, heads=6, patch_size=25,
        interaction_rank=8, subject_bias_bound=.5, dropout=0., use_geometry=True,
        activation_checkpointing=False, gaze_tokens=6, band_width=64, band_heads=4, band_every=2, sample_rate=500)
    _require(c['architecture'] == expected, 'G6 architecture differs from the versioned specification')
    return c


def _prepare(root):
    # Reuse the existing metadata guard without calling its training path.
    from .c_generator_g4_training import _prepare as prepare_g4
    config = _config(root)
    _, architecture, parent_binding = prepare_g4(root)
    parent_path = root / 'artifacts/c_generator_g4_training_v1/manifest.json'
    parent = _read(parent_path)
    _require(_signature(parent['contract']) == parent['signature'], 'Frozen G4 manifest changed')
    for path, digest in parent['contract']['code_sha256'].items():
        _require(_sha(root / path) == digest, f'Frozen G4 source changed: {path}')
    bound = dict(parent_binding['data_binding_sha256'])
    bound['artifacts/c_generator_g4_training_v1/manifest.json'] = _sha(parent_path)
    binding = dict(schema_version=1, config=config, architecture=config['architecture'],
                   geometry=architecture['geometry'],
                   code_sha256={p: _sha(root / p) for p in CODE_FILES},
                   data_binding_sha256=bound,
                   source_archive_sha256=parent_binding['source_archive_sha256'],
                   split_input_sha256=parent_binding['split_input_sha256'],
                   normalization_sha256=parent_binding['normalization_sha256'],
                   parent_training_signature=parent['signature'],
                   scientific_scope=dict(train_count=9656, validation_count=2051,
                       inner_test_accessed=False, outer_validation_accessed=False, outer_test_accessed=False,
                       predictors_trained=False, pretrained_generator_weights_used=False,
                       initialization='fresh; G5 layers reused as code only',
                       auxiliary_package='TRAIN-scaled feature energy score from independent noise rollouts',
                       evaluation_sampling='FP32 Euler100; no CFG; no clipping'))
    return config, binding


def preflight(root):
    root = Path(root).resolve()
    config, binding = _prepare(root)
    return dict(status='passed', metadata_signature=_signature(binding), output=str(root / OUTPUT),
                train_count=9656, validation_count=2051, eeg_rows_read=0, models_constructed=0,
                training_steps=0, creates_training_directory=False,
                variants=config['models_in_order'], max_epochs=100, min_epochs=30,
                patience=10, earliest_patience_stop=40, work_seconds=3600, rest_seconds=600)


def epoch_batches(subjects, cells, *, seed, epoch, batch_size=4):
    """Permutation of every TRAIN row once; paired groups use two cells Ã— two rows.

    Actual XY are never changed. Odd leftovers and stimulus-off rows remain in
    the ordinary flow objective. Both variants consume exactly these batches.
    """
    subjects, cells = np.asarray(subjects), np.asarray(cells)
    _require(subjects.ndim == 1 and subjects.shape == cells.shape and len(subjects) > 0,
             'Bad batch metadata')
    _require(batch_size == 4, 'The response grouping requires batch four')
    rng = np.random.default_rng(seed + epoch)
    batches, leftovers = [], []
    for subject in np.unique(subjects):
        pairs = {}
        for cell in np.unique(cells[subjects == subject]):
            rows = np.flatnonzero((subjects == subject) & (cells == cell))
            rng.shuffle(rows)
            if cell < 0:
                leftovers.extend(rows.tolist())
                continue
            n = len(rows) // 2 * 2
            pairs[int(cell)] = [tuple(map(int, p)) for p in rows[:n].reshape(-1, 2)]
            leftovers.extend(rows[n:].tolist())
        while len(available := [k for k, v in pairs.items() if v]) >= 2:
            a, b = rng.choice(available, 2, replace=False)
            batches.append((pairs[int(a)].pop() + pairs[int(b)].pop(), True))
        for remaining in pairs.values():
            leftovers.extend(x for pair in remaining for x in pair)
    rng.shuffle(leftovers)
    batches.extend((tuple(leftovers[i:i + 4]), False) for i in range(0, len(leftovers), 4))
    rng.shuffle(batches)
    coverage = np.asarray([p for rows, _ in batches for p in rows], dtype=np.int64)
    _require(np.array_equal(np.sort(coverage), np.arange(len(subjects))), 'Epoch did not cover every TRAIN row once')
    return batches


def _atomic_npz(path, arrays):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _bind_manifest(root, output, contract):
    path = output / 'manifest.json'
    signature = _signature(contract)
    if path.exists():
        saved = _read(path)
        _require(saved['signature'] == signature and saved['contract'] == contract,
                 'Existing G6 code/config/data/runtime differs; preserve this run, use a new version')
        for relative, digest in contract['code_sha256'].items():
            _require(_sha(output / 'source_snapshot' / relative) == digest, 'G6 source snapshot changed')
    else:
        _require(not any(p.name not in ('queue.lock', 'source_snapshot') for p in output.iterdir()),
                 'G6 output exists without its manifest')
        for relative in CODE_FILES:
            target = output / 'source_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, target)
        atomic_json(path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
    return signature


def _verify_bindings(root, contract):
    _check_current_files(root, contract)
    for path, digest in contract['data_binding_sha256'].items():
        _require(_sha(root / path) == digest, f'Frozen G6 input changed: {path}')


def _prepare_reference(output, data, geometry, config, signature, boundary):
    """Fit only fixed-feature scales in one TRAIN pass; no learned encoder."""
    import torch
    from .c_generator_g6_distribution import signal_features, FEATURE_VERSION
    path, manifest = output / 'feature_reference.npz', output / 'feature_reference.json'
    if manifest.exists():
        info = _read(manifest)
        _require(info['signature'] == signature and _sha(path) == info['sha256'], 'Feature reference changed')
        with np.load(path, allow_pickle=False) as stored:
            arrays = {k: stored[k].copy() for k in stored.files}
        _require(np.array_equal(arrays['source_indices'], data.train.source_indices), 'TRAIN provenance changed')
        return arrays, info['sha256']
    _require(not path.exists(), 'Reference without certificate; preserve it and inspect before continuing')
    _require(np.array_equal(data.train.source_indices, data.spec.train_indices), 'Reference is not exact inner TRAIN')
    count, mean, m2 = 0, None, None
    step = config['distribution']['reference_batch_size']
    for start in range(0, len(data.train), step):
        boundary()
        batch = data.train.get_batch(range(start, min(start + step, len(data.train))))
        with torch.inference_mode():
            features = signal_features(torch.from_numpy(batch['eeg']), geometry).double()
        n = len(features)
        batch_mean = features.mean(0)
        batch_m2 = (features-batch_mean).square().sum(0)
        if mean is None:
            mean, m2 = batch_mean, batch_m2
        else:
            delta = batch_mean-mean
            m2 = m2 + batch_m2 + delta.square() * (count*n/(count+n))
            mean = mean + delta * (n/(count+n))
        count += n
        if start % (step*50) == 0:
            print(f'G6 TRAIN feature scales: {count}/{len(data.train)}; zero optimizer updates.', flush=True)
    scale = (m2/max(1,count-1)).sqrt().clamp_min(config['distribution']['feature_scale_floor'])
    arrays = dict(source_indices=data.train.source_indices.copy(), feature_mean=mean.float().numpy(),
                  feature_scale=scale.float().numpy())
    _require(count == len(data.train) and all(np.isfinite(v).all() for v in arrays.values()), 'Bad feature scales')
    _atomic_npz(path, arrays)
    digest = _sha(path)
    atomic_json(manifest, dict(signature=signature, sha256=digest, role='inner_train', count=count,
        feature_version=FEATURE_VERSION, optimizer_updates=0, validation_used=False, test_used=False,
        notes=['Five equally weighted feature families; scale floor 0.05.',
               'Signed means, RMS, log band power, ten spatial covariance modes and all channel correlations.',
               'Scales standardize features only; EEG and gaze normalization remain unchanged.'], created_at_utc=_utc()))
    return arrays, digest


def _capture_rng():
    import torch
    n = np.random.get_state()
    return dict(python=random.getstate(), numpy=dict(name=n[0], keys=torch.from_numpy(n[1].astype(np.int64)),
        position=int(n[2]), has_gauss=int(n[3]), cached=float(n[4])),
        torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def _restore_rng(state):
    import torch
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n['name'], n['keys'].cpu().numpy().astype(np.uint32), n['position'], n['has_gauss'], n['cached']))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([t.cpu() for t in state['cuda']])


def _weight_digest(weights):
    digest = hashlib.sha256()
    for key, value in sorted(weights.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _build(root, config, binding, subjects, device):
    import torch
    from .c_generator_g6_model import build_g6
    from .c_generator_pilot import _geometry
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    points, _ = _geometry(root, binding['geometry'])
    geometry = torch.as_tensor(points, dtype=torch.float32)
    model = build_g6(subjects, config['architecture'], electrode_coordinates=geometry).to(device)
    return model, geometry


def _validation(model, view, config, device, boundary):
    import torch
    generator = torch.Generator(device='cpu').manual_seed(config['validation_seed'])
    model.eval()
    total, count = 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(view), config['validation_batch_size']):
            boundary()
            eeg, gaze, subjects = _tensor_batch(view, range(start, min(start + config['validation_batch_size'], len(view))), device)
            t = torch.rand((len(eeg),), generator=generator).to(device)
            noise = torch.randn(eeg.shape, generator=generator).to(device)
            time_grid = t[:, None, None]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                prediction = model((1 - time_grid) * noise + time_grid * eeg, t, gaze, subjects)
            value = float((prediction.float() - (eeg - noise)).square().mean().item())
            _require(math.isfinite(value), 'Nonfinite validation flow loss')
            total += value * len(eeg)
            count += len(eeg)
    _require(count == len(view), 'Incomplete inner validation')
    return total / count


def _quality(model, epoch, panel, data, config, device, destination, signature, boundary):
    import torch
    from .c_generator_g6_model import flow_sample
    from .c_generator_quality import quality_metrics
    directory = destination / 'quality'
    directory.mkdir(exist_ok=True)
    path = directory / f'epoch_{epoch:03d}.json'
    source = data.validation.source_indices[panel].tolist()
    sampling = dict(method='flow_explicit_euler', time_start=0., time_end=1.,
                    steps=config['quality']['sampling_steps'], precision='float32',
                    noise_seed=config['quality']['sampling_seed'], batch_size=config['batch_size'], signal_clipping=False)
    if path.exists():
        previous = _read(path)
        _require(previous['signature'] == signature and previous['epoch'] == epoch and
                 previous['source_indices'] == source and previous['sampling'] == sampling,
                 'Quality report binding changed')
        return previous
    batch = data.validation.get_batch(panel)
    generator = torch.Generator(device='cpu').manual_seed(config['quality']['sampling_seed'])
    noise = torch.randn(batch['eeg'].shape, generator=generator)
    generated = np.empty_like(batch['eeg'])
    print(f'{destination.name}: epoch {epoch} diagnostic, 100 fixed cases Ã— 50 flow evaluations.', flush=True)
    for start in range(0, len(panel), config['batch_size']):
        end = min(start + config['batch_size'], len(panel))
        generated[start:end] = flow_sample(model, noise[start:end].to(device),
            torch.from_numpy(batch['xy'][start:end]).to(device),
            torch.from_numpy(batch['subject_index'][start:end]).to(device),
            steps=config['quality']['sampling_steps'], boundary=boundary).cpu().numpy()
    std = np.asarray(data.normalization['eeg_std'], dtype=np.float64)[None, :, None]
    mean = np.asarray(data.normalization['eeg_mean'], dtype=np.float64)[None, :, None]
    metrics = quality_metrics(batch['eeg'] * std + mean, generated * std + mean, batch['xy'], batch['subject_index'])
    report = dict(signature=signature, epoch=epoch, source_indices=source, sampling=sampling,
                  metrics=metrics, automatic_checkpoint_selection=False, created_at_utc=_utc())
    atomic_json(path, report)
    return report


def estimate_remaining(history, config):
    recent = history[-5:]
    seconds = statistics.median(r['training_active_seconds'] + r['validation_active_seconds'] for r in recent)
    remaining = max(0, config['max_epochs'] - history[-1]['epoch'])
    return dict(completed_epochs=history[-1]['epoch'], median_epoch_compute_seconds=seconds,
        remaining_to_cap_compute_hours=remaining * seconds / 3600,
        remaining_to_cap_hours_with_approximate_rests=remaining * seconds / 3600 * 7 / 6,
        excludes=['quality sampling', 'checkpoint saving', 'offline time'],
        early_stopping_time_is_unknown=True, updated_at_utc=_utc())


def _completed(destination, signature, reference_sha):
    if not (destination / 'result.json').exists():
        return None
    result = _read(destination / 'result.json')
    _require(result['signature'] == signature and result['reference_sha256'] == reference_sha and
             result['status'] == 'completed', 'Completed G6 result has different binding')
    for name, digest in result['artifact_sha256'].items():
        _require(_sha(destination / name) == digest, f'Completed G6 artifact changed: {name}')
    return result


def _train_one(root, output, name, data, panel, reference, reference_sha, config,
               binding, signature, cooling, cancelled, *, device_name='cuda'):
    import torch
    from .c_generator_g6_distribution import distribution_regularization, auxiliary_due, auxiliary_weight
    destination = output / name
    destination.mkdir(exist_ok=True)
    done = _completed(destination, signature, reference_sha)
    if done is not None:
        print(f'{name}: already complete; no training repeated.', flush=True)
        return done
    _require(name == 'g6', 'Unknown G6 variant')
    device = torch.device(device_name)
    model, geometry = _build(root, config, binding, len(data.spec.subject_to_index), device)
    init_digest = _weight_digest(model.state_dict())
    info = dict(signature=signature, variant=name, architecture=config['architecture'],
        parameters=sum(p.numel() for p in model.parameters()), initial_weights_sha256=init_digest,
        pretrained_weights_used=False, extra_pilot_optimizer_updates=0)
    info_path = destination / 'model_info.json'
    if info_path.exists():
        _require(_read(info_path) == info, 'Model initialization changed')
    else:
        atomic_json(info_path, info)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda',
        init_scale=config['amp_initial_scale'], growth_interval=config['amp_growth_interval'])
    noise_generator = torch.Generator(device=device).manual_seed(config['seed'] + 1)
    auxiliary_generator = torch.Generator(device=device).manual_seed(config['seed'] + 2)
    geometry = geometry.to(device)
    feature_scale = torch.as_tensor(reference['feature_scale'], device=device, dtype=torch.float32)
    latest = destination / 'latest.pt'
    state = dict(signature=signature, reference_sha256=reference_sha, variant=name,
        phase='training', current_epoch=1, cursor=0, train_samples=0, optimizer_updates=0,
        train_flow_sum=0.0, train_aux_sum=0.0, train_total_sum=0.0, grouped_batches=0, auxiliary_batches=0,
        epoch_active_seconds=0.0, history=[], stopping=EarlyStopping().state_dict(),
        best_weights=None, stop_reason=None, created_at_utc=_utc())
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        previous = saved['state']
        _require(previous['signature'] == signature and previous['reference_sha256'] == reference_sha and
                 previous['variant'] == name, 'Checkpoint does not belong to this run/reference')
        state = previous
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        noise_generator.set_state(saved['noise_generator'].cpu())
        auxiliary_generator.set_state(saved['auxiliary_generator'].cpu())
        _restore_rng(saved['rng'])
        del saved
        print(f'{name}: resume phase={state["phase"]}, epoch={state["current_epoch"]}, batch={state["cursor"]}.', flush=True)
    stopping = EarlyStopping.from_state_dict(state['stopping'])
    last_save_work = cooling.snapshot()['total_work_seconds']
    checkpoint_safe = True

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def save():
        nonlocal last_save_work
        sync()
        state['stopping'] = stopping.state_dict()
        _atomic_torch_save(latest, dict(state=state, model=model.state_dict(), optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(), noise_generator=noise_generator.get_state(),
            auxiliary_generator=auxiliary_generator.get_state(), rng=_capture_rng()))
        atomic_json(destination / 'history.json', state['history'])
        atomic_json(destination / 'progress.json', dict(signature=signature, variant=name, phase=state['phase'],
            current_epoch=state['current_epoch'], next_batch=state['cursor'], optimizer_updates=state['optimizer_updates'],
            stopping=state['stopping'], updated_at_utc=_utc()))
        last_save_work = cooling.snapshot()['total_work_seconds']
        cooling.flush()

    def boundary(save_allowed=True):
        sync()
        if cancelled():
            raise KeyboardInterrupt
        cooling.check(before_rest=save if save_allowed else None)
        if save_allowed and cooling.snapshot()['total_work_seconds'] - last_save_work >= config['checkpoint_active_seconds']:
            save()

    def weights_checkpoint(path, epoch, weights):
        _atomic_torch_save(path, dict(signature=signature, reference_sha256=reference_sha,
            variant=name, epoch=epoch, architecture=config['architecture'], model=weights,
            objective='conditional_linear_path_flow_matching'))

    try:
        if not latest.exists():
            save()
        while state['phase'] != 'finished':
            epoch = state['current_epoch']
            if state['phase'] == 'training':
                model.train()
                batches = epoch_batches(data.train.subject_indices, data.train.stimulus_indices,
                                        seed=config['shuffle_seed'], epoch=epoch)
                while state['cursor'] < len(batches):
                    boundary()
                    tick = time.perf_counter()
                    chosen, grouped = batches[state['cursor']]
                    eeg, gaze, subjects = _tensor_batch(data.train, chosen, device)
                    checkpoint_safe = False
                    optimizer.zero_grad(set_to_none=True)
                    scalar_t = torch.rand((), device=device, generator=noise_generator)
                    t = scalar_t.expand(len(eeg))
                    noise = torch.randn(eeg.shape, device=device, generator=noise_generator)
                    x = (1 - scalar_t) * noise + scalar_t * eeg
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                        prediction = model(x, t, gaze, subjects)
                    flow_loss = (prediction.float() - (eeg - noise)).square().mean()
                    aux = flow_loss.new_zeros(())
                    use_auxiliary = auxiliary_due(config['distribution'], epoch, state['cursor'])
                    if use_auxiliary:
                        aux = distribution_regularization(model, eeg, gaze, subjects, feature_scale, geometry,
                            generator=auxiliary_generator, steps=config['distribution']['rollout_steps'])
                    weight = auxiliary_weight(config['distribution'], epoch)
                    loss = flow_loss + weight * aux
                    values = [float(v.detach().item()) for v in (flow_loss, aux, loss)]
                    _require(all(math.isfinite(v) for v in values), 'Nonfinite G6 objective; no silent retries')
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'], error_if_nonfinite=True)
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    _require(scaler.get_scale() >= old_scale, 'AMP overflow skipped an update; stop without hidden retries')
                    sync()
                    state['cursor'] += 1
                    state['train_samples'] += len(eeg)
                    state['optimizer_updates'] += 1
                    state['grouped_batches'] += int(grouped)
                    state['auxiliary_batches'] += int(use_auxiliary)
                    for key, value in zip(('train_flow_sum', 'train_aux_sum', 'train_total_sum'), values):
                        state[key] += value * len(eeg)
                    state['epoch_active_seconds'] += time.perf_counter() - tick
                    checkpoint_safe = True
                    del loss, flow_loss, aux, prediction, x, noise, eeg
                    if state['cursor'] % 250 == 0:
                        print(f'{name} epoch {epoch}/100: {state["train_samples"]}/{len(data.train)} rows', flush=True)
                    boundary()
                _require(state['train_samples'] == len(data.train), 'Incomplete training epoch')
                state['phase'] = 'validation'
                save()
            if state['phase'] == 'validation':
                started = cooling.snapshot()['total_work_seconds']
                val = _validation(model, data.validation, config, device, boundary)
                validation_seconds = cooling.snapshot()['total_work_seconds'] - started
                decision = stopping.observe(epoch, val)
                if decision['improved']:
                    state['best_weights'] = _cpu_weights(model)
                state['history'].append(dict(epoch=epoch,
                    training_flow_mse=state['train_flow_sum'] / state['train_samples'],
                    training_feature_energy_score_sparse_average=state['train_aux_sum'] / state['train_samples'],
                    training_total_loss=state['train_total_sum'] / state['train_samples'],
                    validation_flow_mse=val, training_active_seconds=state['epoch_active_seconds'],
                    validation_active_seconds=validation_seconds, optimizer_updates=state['optimizer_updates'],
                    grouped_batches=state['grouped_batches'], auxiliary_batches=state['auxiliary_batches'], **decision))
                state['stop_reason'] = decision['reason']
                state['phase'] = 'quality'
                print(f'{name} epoch {epoch}/100 | train_flow={state["history"][-1]["training_flow_mse"]:.6f} '
                      f'val_flow={val:.6f} best_epoch={stopping.best_epoch} '
                      f'patience={stopping.bad_epochs}/10 (counting after 30)', flush=True)
                save()
            if state['phase'] == 'quality':
                if epoch in config['quality']['epochs'] or state['stop_reason']:
                    path = destination / f'milestone_epoch_{epoch:03d}.pt'
                    if not path.exists():
                        weights_checkpoint(path, epoch, _cpu_weights(model))
                    _quality(model, epoch, panel, data, config, device, destination, signature, boundary)
                _check_current_files(root, binding)
                estimate = estimate_remaining(state['history'], config)
                atomic_json(destination / 'time_estimate.json', estimate)
                print(f'{name}: measured train+validation {estimate["median_epoch_compute_seconds"]:.1f}s/epoch; '
                      f'to cap {estimate["remaining_to_cap_compute_hours"]:.2f} compute hours, before diagnostics/rests.', flush=True)
                if state['stop_reason']:
                    state['phase'] = 'final_quality'
                else:
                    state.update(phase='training', current_epoch=epoch + 1, cursor=0, train_samples=0,
                        train_flow_sum=0., train_aux_sum=0., train_total_sum=0., grouped_batches=0, auxiliary_batches=0, epoch_active_seconds=0.)
                save()
            if state['phase'] == 'final_quality':
                save()
                terminal = _cpu_weights(model)
                weights_checkpoint(destination / 'terminal.pt', epoch, terminal)
                weights_checkpoint(destination / 'best_flow.pt', stopping.best_epoch, state['best_weights'])
                checkpoint_safe = False
                try:
                    model.load_state_dict(state['best_weights'])
                    _quality(model, stopping.best_epoch, panel, data, config, device,
                             destination, signature, lambda: boundary(False))
                finally:
                    model.load_state_dict(terminal)
                    checkpoint_safe = True
                    del terminal
                state['phase'] = 'finished'
                save()
        _verify_bindings(root, binding)
        artifact_paths = list(destination.glob('*.pt')) + list((destination / 'quality').glob('epoch_*.json'))
        artifact_paths += [info_path, destination / 'time_estimate.json', destination / 'history.json']
        result = dict(signature=signature, reference_sha256=reference_sha, variant=name, status='completed',
            completed_epochs=stopping.epoch, best_flow_epoch=stopping.best_epoch,
            best_validation_flow_mse=stopping.best_loss, stop_reason=state['stop_reason'],
            optimizer_updates=state['optimizer_updates'], history=state['history'],
            initial_weights_sha256=init_digest, scientific_quality_selection_performed=False,
            inner_test_accessed=False, outer_validation_accessed=False, outer_test_accessed=False,
            artifact_sha256={p.relative_to(destination).as_posix(): _sha(p) for p in artifact_paths},
            finished_at_utc=_utc())
        atomic_json(destination / 'result.json', result)
        print(f'{name}: complete at epoch {stopping.epoch}; best flow checkpoint={stopping.best_epoch}.', flush=True)
        return result
    except KeyboardInterrupt:
        if checkpoint_safe:
            save()
        print(f'{name}: stopped safely. Rerun the same command to continue.', flush=True)
        raise
    except BaseException as exc:
        atomic_json(destination / 'failure.json', dict(signature=signature, type=type(exc).__name__,
            message=str(exc), failed_at_utc=_utc(), resume_from='latest.pt', automatic_retry=False))
        raise


def _runtime_settings(config):
    import torch
    _require(torch.cuda.is_available(), 'CUDA required; no automatic CPU fallback')
    torch.set_num_threads(config['cpu_threads'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def run_training_queue(root):
    from .c_generator_pilot import _geometry, _runtime_identity
    from .c_generator_training_data import open_training_data
    import torch
    root = Path(root).resolve()
    print('G6: verifying frozen source, split and normalization; this can take a few minutes.', flush=True)
    config, binding = _prepare(root)
    _runtime_settings(config)
    contract = {**binding, 'runtime': _runtime_identity('cuda')}
    output = root / OUTPUT
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(), 'Unsafe G6 output')
    stopped = [False]

    def stop(signum, frame):
        stopped[0] = True
        print('Stop requested: finish current safe batch and save G6.', flush=True)

    previous = signal.signal(signal.SIGINT, stop)
    try:
        with _queue_lock(output):
            signature = _bind_manifest(root, output, contract)
            if (output / 'summary.json').exists():
                summary = _read(output / 'summary.json')
                ref_info = _read(output / 'feature_reference.json')
                _require(ref_info['signature'] == signature and
                         _sha(output / 'feature_reference.npz') == ref_info['sha256'], 'Reference changed')
                results = [_completed(output / name, signature, ref_info['sha256']) for name in config['models_in_order']]
                _require(summary['signature'] == signature and summary['models'] == results and all(results),
                         'Completed summary changed')
                print(f'G6 already complete: {output / "summary.json"}', flush=True)
                return summary
            cooling = CoolingBudget(output / 'cooling.json', config['work_seconds'], config['rest_seconds'],
                                    cancelled=lambda: stopped[0])
            try:
                cooling.check()
                print('G6: opening authorized TRAIN/VALIDATION views and preparing fixed TRAIN statistics.', flush=True)
                with open_training_data(root) as data:
                    panel = data.choose_quality_positions(config['quality']['panel_count'], config['quality']['panel_seed'])
                    source = data.validation.source_indices[panel].tolist()
                    old_panel = _read(root / 'artifacts/c_generator_training_v1/quality_panel.json')
                    _require(old_panel['source_indices'] == source, 'Diagnostic panel differs from earlier generators')
                    panel_info = dict(signature=signature, source_indices=source, validation_positions=panel.tolist())
                    panel_path = output / 'quality_panel.json'
                    if panel_path.exists():
                        _require(_read(panel_path) == panel_info, 'G6 quality panel changed')
                    else:
                        atomic_json(panel_path, panel_info)
                    points, _ = _geometry(root, binding['geometry'])
                    reference, ref_sha = _prepare_reference(output, data, torch.as_tensor(points), config,
                                                          signature, cooling.check)
                    results = []
                    for name in config['models_in_order']:
                        cooling.check()
                        results.append(_train_one(root, output, name, data, panel, reference, ref_sha,
                            config, contract, signature, cooling, lambda: stopped[0]))
                        torch.cuda.empty_cache()
                    cooling.finish()
                    _verify_bindings(root, contract)
                    summary = dict(signature=signature, status='completed', models=results,
                        cooling=cooling.snapshot(), finished_at_utc=_utc(), extra_pilot_optimizer_updates=0,
                        note='One freshly initialized G6; fixed TRAIN feature scales are not a learned encoder or teacher.')
                    atomic_json(output / 'summary.json', summary)
                    return summary
            finally:
                cooling.flush()
    finally:
        signal.signal(signal.SIGINT, previous)

