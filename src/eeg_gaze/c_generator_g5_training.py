"""Two fresh conditional flow models on the frozen C development split.

Import/preflight never train or decode EEG. The manual queue has a single
persistent cooling clock, exact batch-boundary continuation, and weights-only
checkpoint loading. All source/config/data bindings are immutable once started.
G5-base and G5-response have identical initialization, batching, time and noise
streams. Only the latter adds the explicitly documented feature regularizer.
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
from .c_generator_g4_training import CODE_FILES as PARENT_CODE_FILES

CONFIG = 'configs/c_generator_g5_training_v1.json'
OUTPUT = 'artifacts/c_generator_g5_training_v1'
CODE_FILES = tuple(PARENT_CODE_FILES) + (
    CONFIG, 'scripts/c_15_train_g5.py',
    'src/eeg_gaze/c_generator_g5_model.py',
    'src/eeg_gaze/c_generator_g5_response.py',
    'src/eeg_gaze/c_generator_g5_training.py',
)


def _config(root):
    c = _read(root / CONFIG)
    _require(c['schema_version'] == 1 and c['models_in_order'] == ['g5_base', 'g5_response'],
             'Expected independent base/response queue')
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
    _require(c['response']['reference_role'] == 'frozen_inner_train_only', 'References must use TRAIN only')
    for key in ('learning_rate', 'weight_decay', 'gradient_clip_norm', 'amp_initial_scale'):
        _require(math.isfinite(c[key]) and c[key] > 0, f'Invalid {key}')
    _require(c['amp_growth_interval'] > 100 * math.ceil(9656 / 4), 'Unexpected AMP growth')
    for key in ('weight', 'absolute_weight', 'relative_weight', 'variance_weight',
                'bandwidth', 'shrinkage', 'min_effective_count'):
        _require(math.isfinite(c['response'][key]) and c['response'][key] > 0, f'Invalid response {key}')
    _require(isinstance(c['response']['ramp_epochs'], int) and c['response']['ramp_epochs'] > 0,
             'Invalid regularizer ramp')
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
                       paired_ablation='same architecture, fresh initialization, data order, noise and stopping monitor',
                       auxiliary_package='relative response plus weak absolute and variance safeguards'))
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
    """Permutation of every TRAIN row once; paired groups use two cells × two rows.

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
                 'Existing G5 code/config/data/runtime differs; preserve this run, use a new version')
        for relative, digest in contract['code_sha256'].items():
            _require(_sha(output / 'source_snapshot' / relative) == digest, 'G5 source snapshot changed')
    else:
        _require(not any(p.name not in ('queue.lock', 'source_snapshot') for p in output.iterdir()),
                 'G5 output exists without its manifest')
        for relative in CODE_FILES:
            target = output / 'source_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, target)
        atomic_json(path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
    return signature


def _verify_bindings(root, contract):
    _check_current_files(root, contract)
    for path, digest in contract['data_binding_sha256'].items():
        _require(_sha(root / path) == digest, f'Frozen G5 input changed: {path}')


def _prepare_reference(output, data, geometry, config, signature, boundary):
    """One deterministic TRAIN pass; caches fixed statistics, never model weights."""
    import torch
    from .c_generator_g5_response import fixed_features, fit_response_reference, feature_spec
    path, manifest = output / 'response_reference.npz', output / 'response_reference.json'
    if manifest.exists():
        info = _read(manifest)
        _require(info['signature'] == signature and _sha(path) == info['sha256'], 'Response reference changed')
        with np.load(path, allow_pickle=False) as stored:
            arrays = {k: stored[k].copy() for k in stored.files}
        _require(np.array_equal(arrays['source_indices'], data.train.source_indices), 'Reference TRAIN provenance changed')
        return arrays, info['sha256']
    _require(not path.exists(), 'Reference file without certificate; preserve and inspect it before continuing')
    features, gaze, subjects, source = [], [], [], []
    step = config['response']['reference_batch_size']
    for start in range(0, len(data.train), step):
        boundary()
        batch = data.train.get_batch(range(start, min(start + step, len(data.train))))
        with torch.inference_mode():
            f = fixed_features(torch.from_numpy(batch['eeg']), geometry=geometry).cpu().numpy()
        features.append(f)
        gaze.append(batch['xy'])
        subjects.append(batch['subject_index'])
        source.append(batch['source_index'])
        if start % (step * 50) == 0:
            print(f'G5 fixed TRAIN reference: {start + len(f)}/{len(data.train)} rows; zero optimizer updates.', flush=True)
    features, gaze, subjects, source = map(np.concatenate, (features, gaze, subjects, source))
    options = {k: config['response'][k] for k in ('bandwidth', 'shrinkage', 'min_effective_count')}
    reference = fit_response_reference(features, gaze, subjects, source,
        allowed_train_indices=data.spec.train_indices, nominal_cells=data.train.stimulus_indices, **options)
    targets = []
    for start in range(0, len(gaze), 128):
        boundary()
        targets.append(reference.target(gaze[start:start + 128], subjects[start:start + 128]))
    arrays = dict(features=features, gaze=gaze, subject_indices=subjects, source_indices=source,
                  nominal_cells=data.train.stimulus_indices.copy(), feature_scale=reference.feature_scale,
                  **{k: np.concatenate([t[k] for t in targets]) for k in ('mean', 'variance', 'reliability')})
    _require(all(np.isfinite(a).all() for a in arrays.values()), 'Nonfinite response reference')
    _atomic_npz(path, arrays)
    digest = _sha(path)
    atomic_json(manifest, dict(signature=signature, sha256=digest, role='inner_train', count=len(source),
        source_indices_sha256=hashlib.sha256(source.astype('<i8').tobytes()).hexdigest(),
        features=feature_spec(channels=128, sample_rate=500, geometry=True),
        settings=options, inner_validation_used=False, inner_test_used=False, optimizer_updates=0,
        created_at_utc=_utc(), notes=['Conditional statistics are smoothed training estimates, not exact waveform targets.',
        'Two-row variance estimates and one-step clean estimates are noisy training surrogates, not fidelity certification.']))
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
    from .c_generator_g5_model import build_g5
    from .c_generator_pilot import _geometry
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    points, _ = _geometry(root, binding['geometry'])
    geometry = torch.as_tensor(points, dtype=torch.float32)
    model = build_g5(subjects, config['architecture'], electrode_coordinates=geometry).to(device)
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
    from .c_generator_g5_model import flow_sample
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
    print(f'{destination.name}: epoch {epoch} diagnostic, 100 fixed cases × 50 flow evaluations.', flush=True)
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
             result['status'] == 'completed', 'Completed G5 result has different binding')
    for name, digest in result['artifact_sha256'].items():
        _require(_sha(destination / name) == digest, f'Completed G5 artifact changed: {name}')
    return result


def _train_one(root, output, name, data, panel, reference, reference_sha, config,
               binding, signature, cooling, cancelled, *, device_name='cuda'):
    import torch
    from .c_generator_g5_response import response_regularization
    destination = output / name
    destination.mkdir(exist_ok=True)
    done = _completed(destination, signature, reference_sha)
    if done is not None:
        print(f'{name}: already complete; no training repeated.', flush=True)
        return done
    _require(name in ('g5_base', 'g5_response'), 'Unknown G5 variant')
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
    if name == 'g5_response':
        base_info = _read(output / 'g5_base/model_info.json')
        _require(base_info['initial_weights_sha256'] == init_digest, 'Base/response initial weights differ')
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda',
        init_scale=config['amp_initial_scale'], growth_interval=config['amp_growth_interval'])
    noise_generator = torch.Generator(device=device).manual_seed(config['seed'] + 1)
    geometry = geometry.to(device)
    target = {k: torch.as_tensor(reference[k], device=device, dtype=torch.float32)
              for k in ('mean', 'variance', 'reliability', 'feature_scale')}
    latest = destination / 'latest.pt'
    state = dict(signature=signature, reference_sha256=reference_sha, variant=name,
        phase='training', current_epoch=1, cursor=0, train_samples=0, optimizer_updates=0,
        train_flow_sum=0.0, train_aux_sum=0.0, train_total_sum=0.0, grouped_batches=0,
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
            scaler=scaler.state_dict(), noise_generator=noise_generator.get_state(), rng=_capture_rng()))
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
                    if name == 'g5_response' and grouped:
                        rows = list(chosen)
                        aux, _ = response_regularization(x + (1 - scalar_t) * prediction.float(),
                            target['mean'][rows], target['variance'][rows], target['reliability'][rows],
                            grouped=True, t=scalar_t, feature_scale=target['feature_scale'], geometry=geometry,
                            subject_indices=data.train.subject_indices[rows].tolist(),
                            nominal_cells=data.train.stimulus_indices[rows].tolist(),
                            **{k: config['response'][k] for k in ('absolute_weight', 'relative_weight', 'variance_weight')})
                    weight = config['response']['weight'] * min(1.0, epoch / config['response']['ramp_epochs'])
                    loss = flow_loss + weight * aux
                    values = [float(v.detach().item()) for v in (flow_loss, aux, loss)]
                    _require(all(math.isfinite(v) for v in values), 'Nonfinite G5 objective; no silent retries')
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
                    training_response_loss=state['train_aux_sum'] / state['train_samples'],
                    training_total_loss=state['train_total_sum'] / state['train_samples'],
                    validation_flow_mse=val, training_active_seconds=state['epoch_active_seconds'],
                    validation_active_seconds=validation_seconds, optimizer_updates=state['optimizer_updates'],
                    grouped_batches=state['grouped_batches'], **decision))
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
                        train_flow_sum=0., train_aux_sum=0., train_total_sum=0., grouped_batches=0, epoch_active_seconds=0.)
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
    print('G5: verifying frozen source, split and normalization; this can take a few minutes.', flush=True)
    config, binding = _prepare(root)
    _runtime_settings(config)
    contract = {**binding, 'runtime': _runtime_identity('cuda')}
    output = root / OUTPUT
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(), 'Unsafe G5 output')
    stopped = [False]

    def stop(signum, frame):
        stopped[0] = True
        print('Stop requested: finish current safe batch and save G5.', flush=True)

    previous = signal.signal(signal.SIGINT, stop)
    try:
        with _queue_lock(output):
            signature = _bind_manifest(root, output, contract)
            if (output / 'summary.json').exists():
                summary = _read(output / 'summary.json')
                ref_info = _read(output / 'response_reference.json')
                _require(ref_info['signature'] == signature and
                         _sha(output / 'response_reference.npz') == ref_info['sha256'], 'Reference changed')
                results = [_completed(output / name, signature, ref_info['sha256']) for name in config['models_in_order']]
                _require(summary['signature'] == signature and summary['models'] == results and all(results),
                         'Completed summary changed')
                print(f'Both G5 variants already complete: {output / "summary.json"}', flush=True)
                return summary
            cooling = CoolingBudget(output / 'cooling.json', config['work_seconds'], config['rest_seconds'],
                                    cancelled=lambda: stopped[0])
            try:
                cooling.check()
                print('G5: opening authorized TRAIN/VALIDATION views and preparing fixed TRAIN statistics.', flush=True)
                with open_training_data(root) as data:
                    panel = data.choose_quality_positions(config['quality']['panel_count'], config['quality']['panel_seed'])
                    source = data.validation.source_indices[panel].tolist()
                    old_panel = _read(root / 'artifacts/c_generator_training_v1/quality_panel.json')
                    _require(old_panel['source_indices'] == source, 'Diagnostic panel differs from earlier generators')
                    panel_info = dict(signature=signature, source_indices=source, validation_positions=panel.tolist())
                    panel_path = output / 'quality_panel.json'
                    if panel_path.exists():
                        _require(_read(panel_path) == panel_info, 'G5 quality panel changed')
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
                    _require(results[0]['initial_weights_sha256'] == results[1]['initial_weights_sha256'],
                             'Paired initialization guarantee failed')
                    cooling.finish()
                    _verify_bindings(root, contract)
                    summary = dict(signature=signature, status='completed', models=results,
                        cooling=cooling.snapshot(), finished_at_utc=_utc(), extra_pilot_optimizer_updates=0,
                        note='Independent initializations have identical weights. Fixed TRAIN references are not learned encoders.')
                    atomic_json(output / 'summary.json', summary)
                    return summary
            finally:
                cooling.flush()
    finally:
        signal.signal(signal.SIGINT, previous)


def benchmark(root):
    """Synthetic fixed-shape speed/memory probe, no optimizer object or updates.

    Not run by the training command. Writes a separate timing report only;
    random tensors and temporary model weights are discarded on return.
    """
    import torch
    from .c_generator_pilot import _runtime_identity
    from .c_generator_g5_response import fixed_features, response_regularization
    root = Path(root).resolve()
    print('G5 timing probe: verifying inputs; no EEG decoding or optimizer updates.', flush=True)
    config, binding = _prepare(root)
    _runtime_settings(config)
    model, geometry = _build(root, config, binding, 20, torch.device('cuda'))
    geometry = geometry.to('cuda')
    generator = torch.Generator(device='cuda').manual_seed(1309)
    eeg = torch.randn((4, 128, 500), device='cuda', generator=generator)
    noise = torch.randn(eeg.shape, device='cuda', generator=generator)
    gaze = torch.tensor([[-.5, 0.], [-.49, .01], [.5, 0.], [.49, -.01]], device='cuda')
    subjects = torch.zeros(4, dtype=torch.long, device='cuda')
    t = torch.full((4,), .75, device='cuda')
    x = .25 * noise + .75 * eeg
    features = fixed_features(eeg, geometry=geometry).detach()
    feature_scale = features.std(0).clamp_min(.05)
    initial = _weight_digest(model.state_dict())
    result = dict(status='completed', created_at_utc=_utc(), runtime=_runtime_identity('cuda'),
        architecture=config['architecture'], parameters=sum(p.numel() for p in model.parameters()),
        training_updates=0, eeg_rows_read=0, warmup_passes_per_variant=3, timed_passes_per_variant=8,
        assumptions=['Synthetic tensors: excludes real-data I/O, optimizer.step, checkpoint and quality sampling.',
                     'Auxiliary benchmark uses active t=0.75 and all batches grouped; conservative versus gated training.'], variants={})
    for name in config['models_in_order']:
        torch.cuda.reset_peak_memory_stats()
        times = []
        model.train()
        for i in range(11):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            tick = time.perf_counter()
            with torch.autocast('cuda', dtype=torch.float16):
                prediction = model(x, t, gaze, subjects)
            loss = (prediction.float() - (eeg - noise)).square().mean()
            if name == 'g5_response':
                aux, _ = response_regularization(x + .25 * prediction.float(), features,
                    feature_scale.square()[None].expand_as(features), torch.ones(4, device='cuda'),
                    grouped=True, t=t[0], feature_scale=feature_scale, geometry=geometry,
                    subject_indices=[0, 0, 0, 0], nominal_cells=[0, 0, 1, 1],
                    **{k: config['response'][k] for k in ('absolute_weight', 'relative_weight', 'variance_weight')})
                loss = loss + config['response']['weight'] * aux
            (loss * config['amp_initial_scale']).backward()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - tick
            # Keep diagnostic kernel launches/synchronization outside the timed
            # forward/backward interval. Training checks a clipped global norm.
            finite = torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all()
            _require(bool(finite), 'Nonfinite benchmark gradients at configured AMP scale')
            if i >= 3:
                times.append(elapsed)
            del loss, prediction
        result['variants'][name] = dict(median_forward_backward_seconds=statistics.median(times),
            min_seconds=min(times), max_seconds=max(times),
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    model.zero_grad(set_to_none=True)
    model.eval()
    for precision in ('float16', 'float32'):
        times = []
        with torch.inference_mode():
            for i in range(9):
                torch.cuda.synchronize()
                tick = time.perf_counter()
                with torch.autocast('cuda', dtype=torch.float16, enabled=precision == 'float16'):
                    prediction = model(x, t, gaze, subjects)
                torch.cuda.synchronize()
                if i >= 2:
                    times.append(time.perf_counter() - tick)
        result['inference_' + precision + '_batch_seconds'] = statistics.median(times)
    _require(_weight_digest(model.state_dict()) == initial, 'Benchmark unexpectedly changed model weights')
    path = root / 'artifacts/c_generator_g5_benchmark_v1/result.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    result['code_sha256'] = binding['code_sha256']
    result['report_path'] = str(path)
    atomic_json(path, result)
    return result
