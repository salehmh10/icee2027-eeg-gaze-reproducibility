"""G4-only training entrypoint; frozen G1/G2/G3 modules remain untouched.

The resume state machine is adapted from c_generator_training._train_one.
Only explicit run_training_queue opens EEG or updates model parameters.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import shutil
import signal
import statistics
import time

from .c_generator_control import EarlyStopping, CoolingBudget, atomic_json
from .c_generator_training import (
    CODE_FILES as FROZEN_CODE_FILES, _require, _sha, _read, _signature, _utc,
    _queue_lock, _atomic_torch_save, _cpu_weights, _rng_state, _restore_rng,
    _tensor_batch, _validation, _quality, _check_current_files,
)

CONFIG = 'configs/c_generator_g4_training_v1.json'
OUTPUT = 'artifacts/c_generator_g4_training_v1'
CODE_FILES = tuple(FROZEN_CODE_FILES) + (
    CONFIG, 'scripts/c_07_train_g4.py',
    'src/eeg_gaze/c_generator_g4_model.py',
    'src/eeg_gaze/c_generator_g4_training.py',
)


def _config(root):
    config = _read(root / CONFIG)
    baseline = _read(root / 'configs/c_generator_training_v1.json')
    _require(type(config['schema_version']) is int and config['schema_version'] == 1
             and config['models_in_order'] == ['g4']
             and config['model_config_path'] == CONFIG, 'Expected independent G4 queue')
    _require(set(config) == set(baseline) | {'scope', 'models', 'geometry', 'diffusion'},
             'Unknown or missing G4 configuration fields')
    # Preserve the established optimization/stopping/monitoring policy exactly.
    for key, value in baseline.items():
        if key not in ('model_config_path', 'models_in_order'):
            _require(_signature(config.get(key)) == _signature(value),
                     f'G4 shared training policy changed: {key}')
    pilot = _read(root / 'configs/c_generator_pilot_v1.json')
    _require(_signature(config['diffusion']) == _signature(pilot['diffusion']) and
             _signature(config['geometry']) == _signature(pilot['geometry']),
             'G4 diffusion or geometry contract changed')
    expected = dict(channels=128, time_samples=500, num_timesteps=1000,
                    width=192, depth=6, heads=6, patch_size=25,
                    frequency_width=64, frequency_tokens=32, interaction_rank=8,
                    subject_bias_bound=0.5, dropout=0.0, use_geometry=True)
    _require(_signature(config['models']) == _signature({'g4': expected}),
             'Unsupported G4 architecture configuration')
    _require((config['max_epochs'], config['min_epochs'], config['patience']) == (100, 30, 10)
             and config['min_delta'] == 0.0, 'Approved stopping policy changed')
    _require((config['work_seconds'], config['rest_seconds']) == (3600, 600),
             'Expected established training cooling policy')
    _require(config['amp_growth_interval'] > 100 * math.ceil(9656 / config['batch_size']),
             'AMP scale must stay fixed over the training budget')
    return config, {k: config[k] for k in ('models', 'geometry', 'diffusion')}


def _prepare(root):
    """Metadata, code and opaque checksums only; no EEG arrays/model/CUDA."""
    from .c_generator_data import load_generator_split, load_normalization
    from .c_generator_training_data import _load_role_metadata
    from .c_generator_pilot import _geometry
    config, architecture = _config(root)
    parent_path = root / 'artifacts/c_generator_training_v1/manifest.json'
    parent = _read(parent_path)
    _require(parent['signature'] == _signature(parent['contract']), 'Frozen parent manifest changed')
    for relative, digest in parent['contract']['code_sha256'].items():
        _require(_sha(root / relative) == digest, f'Frozen training source changed: {relative}')
    spec = load_generator_split(root)
    load_normalization(root, root / 'artifacts/c_generator_normalization_v1')
    roles, cells = _load_role_metadata(spec)
    _require(len(roles['train'].source_indices) == 9656 and
             len(roles['validation'].source_indices) == 2051 and len(cells) == 25,
             'Frozen C role counts changed')
    _require(spec.input_sha256 == parent['contract']['split_input_sha256'] and
             spec.archive_sha256 == parent['contract']['source_archive_sha256'],
             'G4 data differs from G1/G2/G3')
    bound = dict(spec.input_sha256)
    for name, field in (('normalization.json', 'normalization_sha256'),
                        ('manifest.json', 'normalization_manifest_sha256')):
        relative = 'artifacts/c_generator_normalization_v1/' + name
        _require(_sha(root / relative) == parent['contract'][field], 'Frozen normalization changed')
        bound[relative] = parent['contract'][field]
    _geometry(root, architecture['geometry'])
    bound[architecture['geometry']['path']] = architecture['geometry']['sha256']
    bound['artifacts/c_generator_training_v1/manifest.json'] = _sha(parent_path)
    previous_panel_path = 'artifacts/c_generator_training_v1/quality_panel.json'
    _require(_read(root / previous_panel_path)['signature'] == parent['signature'],
             'Previous training diagnostic panel belongs to another experiment')
    bound[previous_panel_path] = _sha(root / previous_panel_path)
    binding = dict(schema_version=1, config=config,
                   architectures=architecture['models'], diffusion=architecture['diffusion'],
                   geometry=architecture['geometry'],
                   code_sha256={p: _sha(root / p) for p in CODE_FILES},
                   data_binding_sha256=bound,
                   split_input_sha256=spec.input_sha256,
                   source_archive_sha256=spec.archive_sha256,
                   parent_training_signature=parent['signature'],
                   normalization_sha256=parent['contract']['normalization_sha256'],
                   scientific_scope=dict(train_count=9656, validation_count=2051,
                       inner_test_accessed=False, outer_validation_accessed=False,
                       outer_test_accessed=False, extra_pilot_optimizer_steps=0,
                       predictors_trained=False, bulk_generation_performed=False))
    return config, architecture, binding


def preflight(root):
    root = Path(root).resolve()
    _, _, binding = _prepare(root)
    return dict(status='passed', metadata_signature=_signature(binding),
                output=str(root / OUTPUT), train_count=9656, validation_count=2051,
                eeg_rows_read=0, models_constructed=0, training_steps=0,
                creates_output_directory=False,
                policy=dict(max_epochs=100, min_epochs=30, patience=10,
                            earliest_patience_stop=40, work_seconds=3600, rest_seconds=600))


def _bind_manifest(root, output, contract):
    path = output / 'manifest.json'
    signature = _signature(contract)
    if path.exists():
        saved = _read(path)
        _require(saved['signature'] == signature and saved['contract'] == contract,
                 'G4 run binds different code/config/data/hardware; preserve it, no automatic restart')
        for relative, digest in contract['code_sha256'].items():
            _require(_sha(output / 'source_snapshot' / relative) == digest,
                     f'G4 source snapshot changed: {relative}')
    else:
        _require(not any(p.name != 'queue.lock' for p in output.iterdir()),
                 'G4 output exists without its manifest')
        for relative in CODE_FILES:
            destination = output / 'source_snapshot' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, destination)
        atomic_json(path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
    return signature


def _verify_data_bindings(root, contract):
    for relative, digest in contract.get('data_binding_sha256', {}).items():
        _require(_sha(root / relative) == digest, f'Frozen G4 input changed: {relative}')


def estimate_remaining(history, config):
    """Uses completed main-training epochs only, with no additional pilot."""
    recent = history[-5:]
    seconds = statistics.median(row['training_active_seconds'] +
                                row.get('validation_active_seconds', 0.0) for row in recent)
    epoch = history[-1]['epoch']
    remaining = max(0, config.get('max_epochs', 100) - epoch)
    return dict(completed_epochs=epoch, measured_epochs=len(recent),
                median_epoch_compute_seconds=seconds,
                remaining_to_cap_compute_hours=remaining * seconds / 3600,
                based_on='main training plus validation; no extra optimization',
                excludes=['quality sampling', 'checkpoint saving', 'scheduled rests', 'offline time'],
                early_stopping_time_is_unknown=True,
                updated_at_utc=_utc())


def _train_one(root, output, model_name, data, panel, config, architecture_config,
               signature, cooling, cancelled, contract):
    import numpy as np
    import torch
    from .c_generator_g4_model import build_g4
    from .c_generator_pilot import _geometry, cosine_alpha_bar

    _require(model_name == 'g4', 'This queue only trains G4')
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
        artifact_paths += [destination / 'model_info.json', destination / 'time_estimate.json']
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
    model = build_g4(len(data.spec.subject_to_index),
                            architecture_config['models'][model_name],
                            electrode_coordinates=coordinates).to(device)
    atomic_json(destination / 'model_info.json', dict(signature=signature, model='g4',
                parameters=sum(p.numel() for p in model.parameters()),
                architecture=architecture_config['models']['g4'],
                extra_pilot_optimizer_steps=0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                 weight_decay=config['weight_decay'])
    # Inherit the previous queue's fixed scale, without claiming a G4 GPU pilot.
    # Growth is disabled over the budget; overflow fails explicitly, with no
    # hidden retry, alternative precision, extra warm-up or discarded updates.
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
                validation_work_start = cooling.snapshot()['total_work_seconds']
                val = _validation(model, data.validation, alpha_bar, config, device, boundary)
                validation_seconds = cooling.snapshot()['total_work_seconds'] - validation_work_start
                decision = stopping.observe(epoch, val)
                if decision['improved']:
                    state['best_weights'] = _cpu_weights(model)
                state['history'].append(dict(
                    epoch=epoch, training_velocity_mse=state['train_loss_sum'] / state['train_samples'],
                    validation_velocity_mse=val, training_active_seconds=state['epoch_active_seconds'],
                    validation_active_seconds=validation_seconds,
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
                estimate = estimate_remaining(state['history'], config)
                atomic_json(destination / 'time_estimate.json', estimate)
                print(f'G4 measured train+validation: {estimate["median_epoch_compute_seconds"]:.1f}s/epoch; '
                      f'to epoch 100: {estimate["remaining_to_cap_compute_hours"]:.2f} compute hours '
                      '(excludes quality/saves/rests; not a stopping prediction).', flush=True)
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
        _verify_data_bindings(root, contract)
        artifact_paths = sorted((destination / 'quality').glob('epoch_*.json'))
        artifact_paths += sorted(destination.glob('milestone_epoch_*.pt'))
        artifact_paths += [destination / 'model_info.json', destination / 'time_estimate.json']
        result = dict(signature=signature, status='completed', model=model_name,
                      completed_epochs=stopping.epoch, stop_reason=state['stop_reason'],
                      best_denoising_epoch=stopping.best_epoch, best_validation_velocity_mse=stopping.best_loss,
                      optimizer_updates=state['optimizer_updates'], history=state['history'],
                      quality_reports=sorted(p.name for p in (destination / 'quality').glob('epoch_*.json')),
                      scientific_quality_selection_performed=False, extra_pilot_optimizer_steps=0, inner_test_accessed=False,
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
    """Explicit manual launch, one initialization/seed, no separate training pilot."""
    import torch
    from .c_generator_pilot import _runtime_identity
    from .c_generator_training_data import open_training_data
    root = Path(root).resolve()
    config, architecture, binding = _prepare(root)
    output = root / OUTPUT
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(), 'Unsafe G4 output')
    _require(torch.cuda.is_available(), 'CUDA required; no automatic CPU fallback')
    torch.set_num_threads(config['cpu_threads'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    contract = {**binding, 'runtime': _runtime_identity('cuda')}
    requested_stop = [False]

    def request_stop(signum, frame):
        requested_stop[0] = True
        print('Stop requested; finishing the current safe operation and saving G4.', flush=True)

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        with _queue_lock(output):
            signature = _bind_manifest(root, output, contract)
            summary_path = output / 'summary.json'
            if summary_path.exists():
                previous = _read(summary_path)
                _require(previous['signature'] == signature and previous['status'] == 'completed',
                         'Completed G4 summary does not match this experiment')
                result = _train_one(root, output, 'g4', None, None, config, architecture,
                                    signature, None, lambda: requested_stop[0], contract)
                _require(previous['models'] == [result], 'Completed G4 summary changed')
                print(f'G4 already complete; no model or EEG loaded: {summary_path}', flush=True)
                return previous
            cooling = CoolingBudget(output / 'cooling.json', config['work_seconds'],
                                    config['rest_seconds'], cancelled=lambda: requested_stop[0])
            try:
                cooling.check()
                with open_training_data(root) as data:
                    panel = data.choose_quality_positions(count=config['quality']['panel_count'],
                                                          seed=config['quality']['panel_seed'])
                    panel_info = dict(signature=signature, validation_positions=panel.tolist(),
                                      source_indices=data.validation.source_indices[panel].tolist(),
                                      subjects=data.validation.subject_indices[panel].tolist(),
                                      stimulus_indices=data.validation.stimulus_indices[panel].tolist(),
                                      conditioning='actual measured xy, normalized by inner TRAIN statistics')
                    # Ensure diagnostic rows match the previous three generators.
                    previous_panel = _read(root / 'artifacts/c_generator_training_v1/quality_panel.json')
                    _require({k: v for k, v in previous_panel.items() if k != 'signature'} ==
                             {k: v for k, v in panel_info.items() if k != 'signature'},
                             'G4 quality panel differs from the established reference')
                    panel_path = output / 'quality_panel.json'
                    if panel_path.exists():
                        _require(_read(panel_path) == panel_info, 'G4 quality panel changed')
                    else:
                        atomic_json(panel_path, panel_info)
                    result = _train_one(root, output, 'g4', data, panel, config, architecture,
                                        signature, cooling, lambda: requested_stop[0], contract)
                    cooling.finish()
                    _verify_data_bindings(root, contract)
                    summary = dict(signature=signature, status='completed',
                                   finished_at_utc=_utc(), models=[result], cooling=cooling.snapshot(),
                                   extra_pilot_optimizer_steps=0,
                                   note='G4 only. Best denoising weights are not an automatic fidelity winner.')
                    atomic_json(summary_path, summary)
                    print(f'G4 training completed: {summary_path}', flush=True)
                    return summary
            finally:
                cooling.flush()
    finally:
        signal.signal(signal.SIGINT, previous_handler)


