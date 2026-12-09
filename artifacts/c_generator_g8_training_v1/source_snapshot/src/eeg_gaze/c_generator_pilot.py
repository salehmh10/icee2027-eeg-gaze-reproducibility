"""Manually invoked, bounded C pilot; import performs no I/O or tensor work.

One invocation measures one model, seed and batch size. The SAME short updates
check shapes, finite loss/gradients and optimizer execution: there is no separate
smoke-training job, epoch loop, validation pass, automatic retry or model search.
Only cached inner-TRAIN rows are used. Weights and EEG samples are never saved.
This file was authored without executing it. Runtime verification is pending.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import time


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def _write(path, value):
    """Atomic replacement, exclusively inside this pilot's own output tree."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


@contextmanager
def _exclusive(directory):
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / 'pilot.lock'
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError('C pilot lock exists. Check the owning process before '
                           'manually removing a stale lock; no automatic retry.') from exc
    try:
        with os.fdopen(handle, 'w', encoding='ascii') as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        lock.unlink()


def _geometry(root, config):
    """Read a pinned nominal template, never EEG or participant geometry."""
    import numpy as np

    path = (root / config['path']).resolve()
    _require(path.is_relative_to(root), 'Geometry asset must remain inside this project')
    _require(_sha(path) == config['sha256'], 'Nominal electrode template hash changed')
    rows = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        fields = line.split()
        if not fields:
            continue
        _require(len(fields) == 4 and fields[0] not in rows, 'Invalid montage row')
        rows[fields[0]] = [float(v) for v in fields[1:]]
    names = [f'E{i}' for i in range(1, 129)]
    _require(set(rows) == set(names) | {'FidNz', 'FidT9', 'FidT10'},
             'Unexpected labels in the nominal 128-electrode template')
    points = np.asarray([rows[name] for name in names], dtype=np.float64)
    _require(np.isfinite(points).all(), 'Nonfinite nominal electrode coordinates')
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    positive = distances[np.triu_indices(128, 1)]
    _require(np.all(positive > 0), 'Coincident nominal electrode coordinates')
    scale = float(np.median(positive))
    return (points / scale).astype(np.float32), {
        **config, 'channel_names': names, 'normalizing_distance_in_source_units': scale,
        'source_coordinates_verified_against_recordings': False,
    }


def _settings(config, overrides):
    _require(config.get('schema_version') == 1, 'Unexpected C pilot config version')
    keys = ('seed', 'batch_size', 'train_subset_size', 'warmup_steps', 'measured_steps',
            'forward_repeats', 'max_optimizer_steps', 'precision', 'cpu_threads',
            'learning_rate', 'weight_decay', 'gradient_clip_norm', 'amp_initial_scale')
    result = {key: config[key] for key in keys}
    result.update({key: value for key, value in overrides.items() if value is not None})
    for key in ('batch_size', 'train_subset_size', 'measured_steps', 'forward_repeats',
                'cpu_threads', 'max_optimizer_steps'):
        _require(type(result[key]) is int and result[key] > 0, f'Invalid {key}')
    _require(type(result['warmup_steps']) is int and result['warmup_steps'] >= 0,
             'warmup_steps must be a nonnegative integer')
    _require(type(result['seed']) is int and 0 <= result['seed'] < 2 ** 32, 'Invalid seed')
    _require(result['warmup_steps'] + result['measured_steps'] <=
             min(result['max_optimizer_steps'], 100), 'Short pilot is limited to 100 total updates')
    _require(result['batch_size'] <= result['train_subset_size'] <= 256,
             'Require batch_size <= train_subset_size <= 256')
    _require(result['forward_repeats'] <= 100, 'At most 100 single forward calls allowed')
    _require(result['precision'] in ('float32', 'float16', 'bfloat16'), 'Unknown precision')
    for key in ('learning_rate', 'gradient_clip_norm', 'amp_initial_scale'):
        _require(math.isfinite(result[key]) and result[key] > 0, f'Invalid {key}')
    _require(math.isfinite(result['weight_decay']) and result['weight_decay'] >= 0,
             'Invalid weight decay')
    diffusion = config['diffusion']
    _require(diffusion == {
        'num_timesteps': 1000, 'schedule': 'cosine', 'cosine_offset': 0.008,
        'max_beta': 0.999, 'prediction': 'velocity',
        'loss': 'unweighted_mean_squared_error', 'auxiliary_loss_weight': 0.0,
    }, 'This pilot implements only the shared 1000-step cosine velocity objective')
    return result


def cosine_alpha_bar(device):
    """1000 discrete DDPM cumulative alphas, with beta clipping at 0.999."""
    import torch

    grid = torch.arange(1001, dtype=torch.float64, device=device) / 1000
    curve = torch.cos((grid + 0.008) / 1.008 * math.pi / 2).square()
    curve = curve / curve[0]
    betas = (1 - curve[1:] / curve[:-1]).clamp(0, 0.999)
    return torch.cumprod(1 - betas, dim=0).float()


def _timing(values):
    _require(values and all(math.isfinite(v) and v > 0 for v in values), 'Invalid timings')
    ordered = sorted(values)
    return {'count': len(values), 'mean_seconds': statistics.mean(values),
            'median_seconds': statistics.median(values), 'min_seconds': min(values),
            'max_seconds': max(values),
            'p90_seconds': ordered[max(0, math.ceil(0.9 * len(ordered)) - 1)]}


def _runtime_identity(device):
    import torch

    _require(device != 'cuda' or torch.cuda.is_available(),
             'CUDA unavailable; no automatic CPU fallback')
    properties = torch.cuda.get_device_properties(0) if device == 'cuda' else None
    return {
        'python_version': platform.python_version(), 'platform': platform.platform(),
        'torch_version': str(torch.__version__), 'cuda_version': torch.version.cuda,
        'device_name': properties.name if properties is not None else platform.processor(),
        'device_total_memory_bytes': properties.total_memory if properties is not None else None,
        'device_capability': [properties.major, properties.minor] if properties is not None else None,
    }


def _memory_snapshot(device):
    """Best-effort failure diagnostics; no retry, empty-cache call or new tensors."""
    if device != 'cuda':
        return None
    try:
        import torch

        if not torch.cuda.is_initialized():
            return {'cuda_context_initialized': False}
        free, total = torch.cuda.mem_get_info()
        return {
            'allocated_bytes': torch.cuda.memory_allocated(),
            'reserved_bytes': torch.cuda.memory_reserved(),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            'device_free_bytes': free, 'device_total_bytes': total,
        }
    except Exception as exc:
        return {'snapshot_error': type(exc).__name__ + ': ' + str(exc)}


def run_pilot(root, model_name, *, device='cuda', overrides=None, retry_failed=False):
    """Called only by the explicit CLI. Never silently fits normalization."""
    from .c_generator_data import load_generator_split, load_normalization

    root = Path(root).resolve()
    _require(model_name in ('g1', 'g2', 'g3'), 'Choose exactly one generator')
    _require(device in ('cuda', 'cpu'), 'Choose cuda or cpu explicitly')
    started = time.perf_counter()
    config_path = root / 'configs/c_generator_pilot_v1.json'
    config = _json(config_path)
    settings = _settings(config, overrides or {})
    spec = load_generator_split(root)
    norm_dir = root / 'artifacts/c_generator_normalization_v1'
    normalization = load_normalization(root, norm_dir)
    model_config = config['models'][model_name]
    _require(model_config['channels'] == 128 and model_config['time_samples'] == 500
             and model_config['num_timesteps'] == 1000, 'Generator shape/schedule contract changed')
    coordinates, geometry = None, None
    if model_config.get('use_geometry', False):
        coordinates, geometry = _geometry(root, config['geometry'])
    files = ('src/eeg_gaze/c_generator_pilot.py', 'src/eeg_gaze/c_generator_models.py',
             'src/eeg_gaze/c_generator_data.py', 'src/eeg_gaze/development_data.py',
             'src/eeg_gaze/data/io.py', 'scripts/c_02_generator_pilot.py')
    experiment = {
        'model': model_name, 'device': device, 'settings': settings,
        'runtime_identity': _runtime_identity(device),
        'model_config': model_config, 'diffusion': config['diffusion'], 'geometry': geometry,
        'config_sha256': _sha(config_path),
        'normalization_sha256': _sha(norm_dir / 'normalization.json'),
        'normalization_manifest_sha256': _sha(norm_dir / 'manifest.json'),
        'split_input_sha256': spec.input_sha256,
        'source_archive_sha256': spec.archive_sha256,
        'code_sha256': {name: _sha(root / name) for name in files},
    }
    signature = _signature(experiment)
    base = root / 'artifacts/c_generator_pilot_v1'
    with _exclusive(base):
        destination = base / f'{model_name}_{signature[:20]}'
        destination.mkdir(exist_ok=True)
        result_path = destination / 'result.json'
        if result_path.exists():
            previous = _json(result_path)
            _require(previous.get('experiment_signature') == signature,
                     'Existing pilot evidence does not match its signature')
            _require(previous.get('status') == 'completed', 'Invalid completed pilot record')
            print(f'Reusing completed pilot; zero new optimizer updates: {result_path}', flush=True)
            return previous
        previous_attempts = list(destination.glob('attempt_*.json'))
        _require(not previous_attempts or retry_failed,
                 'A previous incomplete/failed attempt exists. Inspect it; '
                 '--retry-failed permits one new bounded attempt, never an automatic retry.')
        attempt_path = destination / f'attempt_{len(previous_attempts) + 1:03d}.json'
        _require(not attempt_path.exists(), 'Attempt numbering conflict; preserve existing evidence')
        report = {
            'schema_version': 1, 'status': 'running', 'experiment_signature': signature,
            'started_at_utc': datetime.now(timezone.utc).isoformat(), 'experiment': experiment,
            'optimizer_attempts': 0, 'optimizer_updates': 0, 'steps': [], 'forward_seconds': [],
            'inner_validation_arrays_accessed': False, 'inner_test_arrays_accessed': False,
            'outer_validation_arrays_accessed': False, 'outer_test_arrays_accessed': False,
            'normalization_fitted_by_pilot': False, 'model_selection_performed': False,
            'full_sampling_performed': False, 'weights_saved': False,
            'quality_or_convergence_validated': False,
        }
        _write(attempt_path, report)
        try:
            _execute(spec, normalization, settings, experiment, report, coordinates, started)
            _require(experiment['code_sha256'] == {name: _sha(root / name) for name in files}
                     and experiment['config_sha256'] == _sha(config_path)
                     and experiment['normalization_sha256'] == _sha(norm_dir / 'normalization.json')
                     and experiment['normalization_manifest_sha256'] == _sha(norm_dir / 'manifest.json'),
                     'Code/config/normalization changed during pilot; do not accept timings')
            _require(load_generator_split(root).input_sha256 == spec.input_sha256,
                     'Frozen split metadata changed during pilot')
            report['status'] = 'completed'
            report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
            report['total_wall_seconds'] = time.perf_counter() - started
            _write(attempt_path, report)
            _write(result_path, report)
            print(f'Bounded pilot completed: {result_path}', flush=True)
            return report
        except BaseException as exc:
            report['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
            report['error'] = {'type': type(exc).__name__, 'message': str(exc)}
            report['failure_memory_snapshot'] = _memory_snapshot(device)
            report['total_wall_seconds'] = time.perf_counter() - started
            report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
            _write(attempt_path, report)
            raise


def _execute(spec, normalization, settings, experiment, report, coordinates, started):
    import numpy as np
    import torch
    from .c_generator_data import load_train_subset
    from .c_generator_models import build_generator

    device = torch.device(experiment['device'])
    cuda = device.type == 'cuda'
    _require(not cuda or torch.cuda.is_available(), 'CUDA unavailable; no automatic CPU fallback')
    _require(cuda or settings['precision'] == 'float32', 'CPU pilot requires --precision float32')
    _require(settings['precision'] != 'bfloat16' or torch.cuda.is_bf16_supported(),
             'Requested bfloat16 is unsupported on this GPU')
    torch.set_num_threads(settings['cpu_threads'])
    random.seed(settings['seed'])
    np.random.seed(settings['seed'])
    torch.manual_seed(settings['seed'])
    if cuda:
        torch.cuda.manual_seed_all(settings['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report['environment'] = {
        'torch_version': str(torch.__version__), 'cuda_version': torch.version.cuda,
        'device': str(device), 'precision': settings['precision'],
        'device_name': torch.cuda.get_device_name(device) if cuda else 'CPU',
        'device_total_memory_bytes': torch.cuda.get_device_properties(device).total_memory if cuda else None,
        'determinism': 'Seeded; cuDNN deterministic, benchmark/TF32 off; bitwise equivalence not promised',
    }
    read_start = time.perf_counter()
    subset = load_train_subset(spec, count=settings['train_subset_size'], seed=settings['seed'],
                               normalization=normalization)
    report['train_subset_load_seconds'] = time.perf_counter() - read_start
    report['train_source_indices'] = subset['source_index'].tolist()
    report['train_subset_count'] = int(len(subset['eeg']))
    cpu = {name: torch.from_numpy(np.ascontiguousarray(subset[key]))
           for name, key in (('eeg', 'eeg'), ('gaze', 'xy'), ('subjects', 'subject_index'))}
    _require(cpu['eeg'].shape == (settings['train_subset_size'], 128, 500)
             and cpu['gaze'].shape == (settings['train_subset_size'], 2), 'Wrong pilot tensor shapes')
    cpu['subjects'] = cpu['subjects'].long()
    _require(bool(torch.isfinite(cpu['eeg']).all()) and bool(torch.isfinite(cpu['gaze']).all())
             and bool((cpu['subjects'] >= 0).all())
             and bool((cpu['subjects'] < len(spec.subject_to_index)).all()),
             'Pilot cached values/subject indices violate the model input contract')
    if cuda:
        cpu = {key: tensor.pin_memory() for key, tensor in cpu.items()}
        torch.cuda.reset_peak_memory_stats(device)
    coordinate_tensor = None if coordinates is None else torch.as_tensor(coordinates, dtype=torch.float32)
    model = build_generator(experiment['model'], len(spec.subject_to_index),
                            experiment['model_config'], electrode_coordinates=coordinate_tensor).to(device)
    report['parameter_count'] = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'],
                                 weight_decay=settings['weight_decay'])
    amp = cuda and settings['precision'] != 'float32'
    amp_dtype = torch.bfloat16 if settings['precision'] == 'bfloat16' else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=amp and amp_dtype == torch.float16,
                                  init_scale=settings['amp_initial_scale'])
    alpha_bar = cosine_alpha_bar(device)
    synchronize = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)
    synchronize()
    report['setup_wall_seconds'] = time.perf_counter() - started
    batch_size = settings['batch_size']
    total = settings['warmup_steps'] + settings['measured_steps']
    model.train()
    for step in range(total):
        if step == settings['warmup_steps'] and cuda:
            report['warmup_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
            report['warmup_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
        synchronize()
        tick = time.perf_counter()
        report['optimizer_attempts'] += 1
        positions = (torch.arange(batch_size) + step * batch_size) % len(cpu['eeg'])
        eeg, gaze, subjects = [cpu[key].index_select(0, positions).to(device, non_blocking=cuda)
                               for key in ('eeg', 'gaze', 'subjects')]
        optimizer.zero_grad(set_to_none=True)
        t = torch.randint(0, 1000, (batch_size,), device=device)
        alpha = alpha_bar[t].sqrt().view(-1, 1, 1)
        sigma = (1 - alpha_bar[t]).sqrt().view(-1, 1, 1)
        noise = torch.randn_like(eeg)
        noisy = alpha * eeg + sigma * noise
        target = alpha * noise - sigma * eeg
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
            prediction = model(noisy, t, gaze, subjects)
        _require(prediction.shape == eeg.shape, 'Denoiser must preserve [batch,128,500]')
        loss = (prediction.float() - target).square().mean()
        _require(bool(torch.isfinite(loss).item()), 'Nonfinite pilot objective; no retry')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        # This also fails immediately on any nonfinite unscaled gradient. No
        # hidden loop seeks extra successful AMP steps beyond the user budget.
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), settings['gradient_clip_norm'], error_if_nonfinite=True)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        applied = scaler.get_scale() >= old_scale
        report['optimizer_updates'] += int(applied)
        synchronize()
        seconds = time.perf_counter() - tick
        report['steps'].append({
            'step': step + 1, 'phase': 'warmup' if step < settings['warmup_steps'] else 'measured',
            'seconds': seconds, 'loss': float(loss.detach().item()),
            'unscaled_pre_clip_grad_norm': float(grad_norm.detach().item()),
            'optimizer_update_applied': applied, 'amp_scale': float(scaler.get_scale()),
        })
        _require(applied, 'Optimizer update skipped; pilot stops without retrying')
        print(f"{experiment['model']} step {step + 1}/{total}: {seconds:.4f}s", flush=True)
    durations = [row['seconds'] for row in report['steps'] if row['phase'] == 'measured']
    report['training_step_timing'] = _timing(durations)
    report['training_windows_per_second'] = batch_size / statistics.mean(durations)
    report['training_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device) if cuda else None
    report['training_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(device) if cuda else None
    batches = math.ceil(len(spec.train_indices) / batch_size)
    report['epoch_compute_projection'] = {
        'train_windows': len(spec.train_indices), 'optimizer_updates_per_epoch': batches,
        'seconds': batches * statistics.mean(durations),
        'excludes': ['full-data loader/cache misses', 'validation', 'EMA', 'checkpoint IO', 'thermal drift'],
        'interpretation': 'Compute projection from a small cached training subset, not measured full training',
    }
    optimizer.zero_grad(set_to_none=True)
    del prediction, target, loss
    model.eval()
    synchronize()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        # One untimed forward warmup; these are SINGLE denoiser calls, not EEG
        # generation. No iterative sampler or additional optimizer updates run.
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
            warmup_prediction = model(noisy, t, gaze, subjects)
        _require(bool(torch.isfinite(warmup_prediction).all().item()), 'Nonfinite forward output')
        del warmup_prediction
        for _ in range(settings['forward_repeats']):
            synchronize()
            tick = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                output = model(noisy, t, gaze, subjects)
            synchronize()
            report['forward_seconds'].append(time.perf_counter() - tick)
            _require(bool(torch.isfinite(output).all().item()), 'Nonfinite denoiser output')
            del output
    report['single_denoiser_forward_timing'] = _timing(report['forward_seconds'])
    report['forward_warmup_calls'] = 1
    report['forward_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device) if cuda else None
    report['forward_memory_note'] = (
        'Includes resident training optimizer state and training tensors; not pure sampler memory')
    report['timing_scope'] = (
        'Training wall time includes cached CPU batch selection, transfer, noising, forward/backward, '
        'finite checks, clipping and optimizer; CUDA synchronized. Forward time measures only one '
        'denoiser call at the same fixed batch/noise level, with no CPU transfer or iterative sampler.')
