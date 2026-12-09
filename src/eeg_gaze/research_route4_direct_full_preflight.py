"""Explicit-pipeline-only synthetic CUDA checks for Route4 direct-full v2.

Importing this module performs no checks or GPU work. The caller must hold
the pipeline's exclusive lock before calling ``ensure_preflight``. Metadata
verification is separate and never imports the training runtime or torch.
No function opens an EEG/gaze archive or fits real-data preprocessing.
"""
from __future__ import annotations

import gc
import hashlib
import math
import time


_EXPERIMENTS = (
    'temporal_backbone', 'amplitude_bypass', 'concat_control',
    'offset_control', 'conditional_gain', 'population_readout',
)
_VARIANTS = ('backbone', 'amplitude', 'concat', 'offset', 'gain', 'population')
_MATCHED = ('concat_control', 'offset_control', 'conditional_gain')
_UPDATES = 4
_MAX_ATTEMPTS = 20
_SHAPE = [8, 128, 500]


def _context():
    from .research_route4_direct_full_common import (
        BASE, CONFIG, FLAGS, digest, load_prepared, read_json, require, source_hashes,
    )
    load_prepared()
    config = read_json(CONFIG)
    require(set(config['experiments']) == set(_EXPERIMENTS),
            'Synthetic preflight requires all six registered Route4 experiments')
    require([config['experiments'][name]['variant'] for name in _EXPERIMENTS]
            == list(_VARIANTS), 'Route4 synthetic experiment variants changed')
    policy = config['preflight']
    require(policy['data'] == 'synthetic_only'
            and policy['experiments'] == list(_EXPERIMENTS)
            and policy['matched_experiments'] == list(_MATCHED)
            and type(policy['updates_per_experiment']) is int
            and policy['updates_per_experiment'] == _UPDATES,
            'Synthetic preflight policy changed')
    for key in ('record_actual_parameter_counts', 'require_equal_matched_parameter_counts',
                'require_equal_matched_initial_function',
                'require_finite_loss_gradients_parameters', 'no_eeg_or_gaze_archive_access'):
        require(policy.get(key) is True, f'Synthetic preflight policy must enable {key}')
    profiles = {name: {**config['training'], **value}
                for name, value in config['profiles'].items()}
    require(set(profiles) == {'screen', 'full'}, 'Unexpected preflight profiles')
    settings = profiles['screen']
    require(settings['micro_batch_size'] == _SHAPE[0] and settings['amp'] is True
            and settings['amp_dtype'] == 'float16', 'Expected microbatch 8 with float16 AMP')
    seed = settings['seeds'][0]
    binding = {
        'schema_version': 1, 'kind': 'synthetic_only', 'status': 'completed',
        'route': 'route4', 'protocol_id': config['protocol_id'], 'profile': 'screen',
        'seed': seed, 'config_sha256': digest(CONFIG),
        'prepared_sha256': digest(BASE / 'prepared.json'), 'code_sha256': source_hashes(),
        'settings': settings, 'profile_settings': profiles,
        'microbatch_shape': _SHAPE, 'real_training_started': False,
        'real_data_loaded': False, 'eeg_or_gaze_archive_accessed': False,
        'transform_source': 'synthetic_unit_channel_scales_and_fixed_5x5_anchors',
        **FLAGS,
    }
    return BASE / 'preflight.json', config, settings, binding


def _validate(result, expected):
    from .research_route4_direct_full_common import require

    require(isinstance(result, dict), 'Invalid synthetic preflight record')
    for key, value in expected.items():
        require(result.get(key) == value and (not isinstance(value, bool)
                or result.get(key) is value), f'Synthetic preflight binding changed: {key}')
    environment = result.get('environment')
    require(isinstance(environment, dict), 'Missing preflight environment')
    for key in ('python', 'torch', 'numpy', 'transformers', 'safetensors', 'cuda', 'gpu'):
        require(isinstance(environment.get(key), str) and bool(environment[key]),
                f'Invalid preflight environment: {key}')
    require(environment.get('amp') is True and environment.get('amp_dtype') == 'float16'
            and environment.get('cpu_threads') == expected['settings']['cpu_threads']
            and environment.get('cudnn_deterministic') is True
            and environment.get('cudnn_benchmark') is False
            and environment.get('tf32') is False, 'Preflight runtime settings changed')
    models, counts = result.get('models'), result.get('parameter_counts')
    require(isinstance(models, dict) and set(models) == set(_EXPERIMENTS)
            and isinstance(counts, dict) and set(counts) == set(_EXPERIMENTS),
            'Synthetic preflight must cover every model exactly once')
    for name, variant in zip(_EXPERIMENTS, _VARIANTS):
        row = models[name]
        require(isinstance(row, dict) and row.get('variant') == variant,
                f'Invalid preflight model record: {name}')
        count = row.get('parameter_count')
        require(type(count) is int and count > 0 and counts[name] == count
                and row.get('trainable_parameter_count') == count,
                f'Invalid actual parameter count: {name}')
        require(type(row.get('successful_updates')) is int
                and row['successful_updates'] == _UPDATES,
                f'Four successful synthetic updates are required: {name}')
        attempts, skipped = row.get('attempts'), row.get('amp_overflow_steps_before_success')
        require(type(attempts) is int and _UPDATES <= attempts <= _MAX_ATTEMPTS
                and type(skipped) is int and skipped == attempts - _UPDATES,
                f'Invalid synthetic AMP attempt counters: {name}')
        for key in ('step_seconds_including_warmup', 'successful_loss_values'):
            values = row.get(key)
            require(isinstance(values, list) and len(values) == _UPDATES
                    and all(type(v) in (int, float) and math.isfinite(v) and v >= 0
                            for v in values), f'Invalid finite synthetic results: {name}/{key}')
        for key in ('finite_outputs', 'finite_successful_gradients', 'finite_parameters'):
            require(row.get(key) is True, f'Missing finite-update proof: {name}/{key}')
        for key in ('peak_allocated_bytes', 'peak_reserved_bytes'):
            require(type(row.get(key)) is int and row[key] > 0,
                    f'Invalid synthetic memory measurement: {name}/{key}')
        require(row['peak_reserved_bytes'] >= row['peak_allocated_bytes'],
                f'Inconsistent synthetic memory measurements: {name}')
    checks = result.get('matched_checks')
    require(isinstance(checks, dict) and checks.get('experiments') == list(_MATCHED)
            and checks.get('seed') == expected['seed'] and checks.get('mode') == 'eval_float32'
            and checks.get('parameter_counts_equal') is True
            and checks.get('initial_states_identical') is True
            and checks.get('initial_outputs_identical') is True,
            'Missing matched-control initialization proof')
    require(len({counts[name] for name in _MATCHED}) == 1,
            'Concat, offset and gain must have identical actual parameter counts')
    for key in ('initial_state_sha256', 'initial_output_sha256'):
        values = [models[name].get(key) for name in _MATCHED]
        require(all(isinstance(v, str) and len(v) == 64
                    and all(c in '0123456789abcdef' for c in v) for v in values)
                and len(set(values)) == 1, f'Matched-control {key} differs')
    return result


def verify_preflight():
    """Verify frozen synthetic evidence using metadata only; never run CUDA."""
    from .research_route4_direct_full_common import read_json, require
    path, _, _, expected = _context()
    require(path.is_file(), 'Run the explicit Route4 pipeline synthetic preflight first')
    return _validate(read_json(path), expected)


def _tensor_digest(items):
    digest_value = hashlib.sha256()
    for name, tensor in items:
        value = tensor.detach().cpu().contiguous()
        digest_value.update(f'{name}:{value.dtype}:{tuple(value.shape)}\n'.encode('utf-8'))
        digest_value.update(value.numpy().tobytes())
    return digest_value.hexdigest()


def ensure_preflight():
    """Run once under the caller's exclusive lock, or verify matching evidence.

    Only the manually invoked pipeline may call this function. Failed checks
    leave no completed preflight file. Synthetic timings are not epoch-time
    estimates, and the synthetic transform is never saved for real training.
    """
    from .research_route4_direct_full_common import freeze_json, read_json, require
    from .research_route4_direct_full_training import (
        build_model, make_optimizer, runtime, seed_all, settings_for,
    )
    import torch

    path, config, settings, expected = _context()
    require(settings_for(config, 'screen') == settings, 'Preflight settings resolver differs')
    environment = runtime(settings)
    if path.exists():
        result = _validate(read_json(path), expected)
        require(result['environment'] == environment, 'Synthetic preflight environment changed')
        return result

    seed = expected['seed']
    transform = {'rms_scale': [1.0] * 128,
                 'anchors': [[float(x), float(y)] for x in (0, 100, 200, 300, 400)
                             for y in (0, 100, 200, 300, 400)]}
    generator = torch.Generator(device='cpu').manual_seed(seed)
    synthetic_x = torch.randn(*_SHAPE, generator=generator)
    synthetic_y = torch.randn(_SHAPE[0], 2, generator=generator) * 100 + 300
    reference_state = reference_output = None
    results = {}
    for name in _EXPERIMENTS:
        model = optimizer = scaler = scheduler = x = y = prediction = loss = None
        state = output = norm = None
        try:
            seed_all(seed, settings['cpu_threads'])
            spec = config['experiments'][name]
            model = build_model('route4', spec, config, transform, None).to('cuda')
            parameter_count = sum(p.numel() for p in model.parameters())
            trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            require(parameter_count == trainable_count == model.trainable_parameter_count
                    == model.design_metadata['trainable_parameter_count'],
                    f'Actual parameter count disagrees with model metadata: {name}')
            row = {'variant': spec['variant'], 'parameter_count': parameter_count,
                   'trainable_parameter_count': trainable_count}
            x, y = synthetic_x.to('cuda'), synthetic_y.to('cuda')
            if name in _MATCHED:
                model.eval()
                state = {key: value.detach().cpu().clone()
                         for key, value in model.state_dict().items()}
                with torch.no_grad(), torch.autocast('cuda', enabled=False):
                    output = model(x).detach().cpu()
                require(tuple(output.shape) == (_SHAPE[0], 2)
                        and bool(torch.isfinite(output).all()), 'Invalid matched initial output')
                if name == _MATCHED[0]:
                    reference_state, reference_output = state, output
                else:
                    require(list(state) == list(reference_state)
                            and all(torch.equal(state[key], reference_state[key]) for key in state),
                            f'Matched initial state differs: {name}')
                    require(torch.equal(output, reference_output),
                            f'Matched initial evaluation output differs: {name}')
                row.update(initial_state_sha256=_tensor_digest(state.items()),
                           initial_output_sha256=_tensor_digest([('output', output)]))
            optimizer, scheduler = make_optimizer(model, config, 'screen', settings, spec)
            scaler = torch.amp.GradScaler('cuda', enabled=True,
                                         init_scale=settings['amp_init_scale'])
            durations, losses, skipped = [], [], 0
            torch.cuda.reset_peak_memory_stats()
            model.train()
            for attempt in range(1, _MAX_ATTEMPTS + 1):
                torch.cuda.synchronize()
                start = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.float16, enabled=True):
                    prediction = model(x)
                require(prediction.shape == y.shape and bool(torch.isfinite(prediction).all()),
                        f'Invalid synthetic prediction: {name}')
                loss = (prediction.float() - y).square().mean()
                require(bool(torch.isfinite(loss)), f'Nonfinite synthetic objective: {name}')
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                finite_gradients = all(p.grad is None or bool(torch.isfinite(p.grad).all())
                                       for p in model.parameters())
                clip = settings.get('gradient_clip_norm')
                if clip is not None:
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip,
                                                         error_if_nonfinite=False)
                    finite_gradients = finite_gradients and bool(torch.isfinite(norm))
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                torch.cuda.synchronize()
                if scaler.get_scale() < old_scale:
                    skipped += 1
                else:
                    require(finite_gradients, f'Nonfinite successful synthetic gradient: {name}')
                    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()),
                            f'Nonfinite synthetic model parameters: {name}')
                    durations.append(time.perf_counter() - start)
                    losses.append(float(loss.detach().cpu()))
                if len(durations) == _UPDATES:
                    break
            require(len(durations) == _UPDATES,
                    f'AMP did not reach four finite synthetic updates within 20 attempts: {name}')
            row.update(successful_updates=len(durations), attempts=attempt,
                       step_seconds_including_warmup=durations, successful_loss_values=losses,
                       amp_overflow_steps_before_success=skipped, finite_outputs=True,
                       finite_successful_gradients=True, finite_parameters=True,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved())
            results[name] = row
        finally:
            model = optimizer = scaler = scheduler = x = y = prediction = loss = None
            state = output = norm = None
            gc.collect()
            torch.cuda.empty_cache()
        print(f'Route4 synthetic preflight passed: {name} ({parameter_count:,} parameters)', flush=True)
    result = {**expected, 'environment': environment, 'models': results,
              'parameter_counts': {name: row['parameter_count'] for name, row in results.items()},
              'matched_checks': {'experiments': list(_MATCHED), 'seed': seed, 'mode': 'eval_float32',
                                 'parameter_counts_equal': True, 'initial_states_identical': True,
                                 'initial_outputs_identical': True}}
    _validate(result, expected)
    freeze_json(path, result)
    return _validate(read_json(path), expected)
