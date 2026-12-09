"""Matched, resumable ten-epoch G8 distribution fine-tuning engine.

Only the explicitly invoked queue calls this engine. All original generator
sources remain unchanged. Each arm starts from its own identical base weights
and fresh optimizer. A supplied callback defines the auxiliary feature score;
this engine owns its independent, subject-uniform TRAIN condition sampling.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch

from .c_generator_control import atomic_json
from .c_generator_g6_training import _capture_rng, _restore_rng, _weight_digest, epoch_batches
from .c_generator_g8_recovery_step import NumericRecoveryError, stable_step
from .c_generator_training import (
    _atomic_torch_save, _check_current_files, _cpu_weights, _read, _require,
    _sha, _signature, _tensor_batch, _utc,
)


def _validate_config(config):
    _require(config['max_epochs'] == 10, 'Matched experiment requires exactly ten epochs')
    _require(config['batch_size'] == config['validation_batch_size'] == 4,
             'Matched experiment requires batch four')
    _require(config['learning_rate'] == 1e-5, 'Expected shared constant learning rate 1e-5')
    _require(config['validation_precision'] == 'float32', 'Fixed validation must use float32')
    _require(config.get('milestones', [5, 10]) == [5, 10], 'Expected milestones five and ten')
    d = config['distribution']
    _require((d['every_batches'], d['rollout_steps'], d['ramp_epochs'], d['weight']) ==
             (16, 16, 2, .05), 'Unexpected matched auxiliary schedule')
    _require(d.get('warmup_epochs', 0) == 0, 'No auxiliary warmup before the two-epoch ramp')
    _require(config['checkpoint_active_seconds'] == 300, 'Expected five-minute active checkpoint interval')
    for key in ('seed', 'shuffle_seed', 'validation_seed'):
        _require(type(config[key]) is int and config[key] >= 0, f'Invalid {key}')
    for key in ('gradient_clip_norm', 'amp_initial_scale', 'learning_rate'):
        _require(math.isfinite(config[key]) and config[key] > 0, f'Invalid {key}')
    _require(math.isfinite(config['weight_decay']) and config['weight_decay'] >= 0,
             'Invalid AdamW weight decay')
    _require(config['amp_initial_scale'] >= 1 and type(config['amp_growth_interval']) is int
             and config['amp_growth_interval'] > 0, 'Invalid AMP policy')


def _subject_uniform_positions(groups, generator):
    """One independent uniformly chosen subject, then one of that subject's rows."""
    subject = int(torch.randint(len(groups), (1,), generator=generator).item())
    rows = groups[subject]
    position = int(torch.randint(len(rows), (1,), generator=generator).item())
    return [int(rows[position])]


def _validation_fp32(model, view, config, device, boundary):
    """Fixed CPU-noise protocol of G6, now explicitly FP32 for both arms."""
    generator = torch.Generator(device='cpu').manual_seed(config['validation_seed'])
    model.eval()
    total, count = 0., 0
    with torch.inference_mode():
        for start in range(0, len(view), config['validation_batch_size']):
            boundary()
            eeg, gaze, subjects = _tensor_batch(view,
                range(start, min(start + config['validation_batch_size'], len(view))), device)
            t = torch.rand((len(eeg),), generator=generator).to(device)
            noise = torch.randn(eeg.shape, generator=generator).to(device)
            grid = t[:, None, None]
            with torch.autocast(device_type=device.type, enabled=False):
                prediction = model((1 - grid) * noise + grid * eeg, t, gaze, subjects)
            value = float((prediction.float() - (eeg - noise)).square().mean().item())
            _require(math.isfinite(value), 'Nonfinite FP32 validation flow loss')
            total += value * len(eeg)
            count += len(eeg)
    _require(count == len(view) and count > 0, 'Incomplete inner validation')
    return total / count


def _resume_state(saved, signature, reference_sha, name, init_digest, config, train):
    state = saved['state']
    _require(state['signature'] == signature and state['reference_sha256'] == reference_sha
             and state['variant'] == name and state['initial_weights_sha256'] == init_digest
             and state['config_signature'] == _signature(config), 'Checkpoint experiment binding differs')
    _require(state['phase'] in ('training', 'validation', 'epoch_artifacts', 'finalizing', 'finished'),
             'Unknown checkpoint phase')
    epoch = state['current_epoch']
    _require(type(epoch) is int and 1 <= epoch <= 10, 'Invalid checkpoint epoch')
    batches = epoch_batches(train.subject_indices, train.stimulus_indices,
                            seed=config['shuffle_seed'], epoch=epoch)
    cursor = state['cursor']
    _require(type(cursor) is int and 0 <= cursor <= len(batches), 'Invalid checkpoint cursor')
    expected_samples = sum(len(rows) for rows, _ in batches[:cursor])
    _require(state['train_samples'] == expected_samples, 'Checkpoint samples/cursor disagree')
    completed_epochs = epoch - 1 if state['phase'] in ('training', 'validation') else epoch
    _require(len(state['history']) == completed_epochs and
             [row['epoch'] for row in state['history']] == list(range(1, completed_epochs + 1)),
             'Checkpoint history/phase disagree')
    if state['phase'] != 'training':
        _require(cursor == len(batches), 'Nontraining phase contains a partial training epoch')
    if state['phase'] in ('finalizing', 'finished'):
        _require(epoch == 10, 'Early terminal checkpoint is forbidden')
    previous_updates = sum(len(epoch_batches(train.subject_indices, train.stimulus_indices,
                                            seed=config['shuffle_seed'], epoch=e))
                           for e in range(1, epoch))
    _require(state['optimizer_updates'] == previous_updates + cursor,
             'Checkpoint update count/cursor disagree')
    _require(state['auxiliary_condition_policy'] == 'subject_uniform_then_train_row_uniform',
             'Auxiliary sampling policy changed')
    policy = state['numeric_policy']
    _require(policy['mode'] in ('float16', 'float32') and policy['min_scale'] == 1.
             and policy['bf16_supported'] is False
             and policy['max_attempts'] == max(2, math.ceil(math.log2(config['amp_initial_scale'])) + 2),
             'Checkpoint numerical recovery policy differs')
    if state['history']:
        best = min(state['history'], key=lambda row: row['validation_flow_mse'])
        _require(state['best_weights'] is not None and state['best_flow_epoch'] == best['epoch']
                 and state['best_validation_flow_mse'] == best['validation_flow_mse'],
                 'Checkpoint best-flow diagnostic/history disagree')
    return state


def _completed(destination, signature, reference_sha):
    path = destination / 'result.json'
    if not path.exists():
        return None
    result = _read(path)
    _require(result['status'] == 'completed' and result['signature'] == signature
             and result['reference_sha256'] == reference_sha and result['completed_epochs'] == 10
             and result['variant'] == destination.name and result['terminal_epoch'] == 10
             and result['primary_checkpoint'] == 'terminal.pt',
             'Completed fine-tuning result binding differs')
    required = {'terminal.pt', 'best_flow.pt', 'milestone_epoch_005.pt', 'milestone_epoch_010.pt',
                'latest.pt', 'model_info.json', 'history.json', 'time_estimate.json'}
    _require(required <= set(result['artifact_sha256']), 'Completed result omits required artifacts')
    _require([row['epoch'] for row in result['history']] == list(range(1, 11)),
             'Completed result omits fixed training epochs')
    for relative, digest in result['artifact_sha256'].items():
        target = (destination / relative).resolve()
        _require(target.is_relative_to(destination.resolve()) and _sha(target) == digest,
                 f'Completed fine-tuning artifact changed: {relative}')
    return result


def train_arm(root, output, name, data, reference, reference_sha, config, binding, signature,
              cooling, cancelled, *, model_builder, aux_loss, quality_callback=None,
              device_name='cuda'):
    """Train one matched arm; callers supply the guarded queue and fixed-base loader.

    ``model_builder()`` returns ``(model, geometry)``. ``aux_loss`` receives
    ``(model, batch, geometry, generator, steps)`` with batch containing EEG,
    xy, subject_index tensors for one TRAIN row and a train_positions list.
    The auxiliary callback must use two independent FP32 rollouts and consume
    its supplied RNG identically in both arms. It must not mutate model state.
    Optional quality_callback(model, epoch, destination, boundary) is called
    at milestones only; the production queue performs quality after training.
    The queue must defer SIGINT to ``cancelled`` so optimizer updates are atomic
    with respect to user cancellation. CPU operation is for injected toy tests.
    """
    _validate_config(config)
    _require(name in ('control', 'targeted'), 'Unknown matched fine-tuning arm')
    root, output = Path(root).resolve(), Path(output).resolve()
    _require(output.is_relative_to(root), 'Fine-tuning output must stay in the project')
    destination = output / name
    destination.mkdir(parents=True, exist_ok=True)
    _require(not destination.is_symlink(), 'Fine-tuning destination cannot be a symlink')
    done = _completed(destination, signature, reference_sha)
    if done is not None:
        return done
    device = torch.device(device_name)
    _require(device.type in ('cpu', 'cuda'), 'Unsupported training device')
    _require(device.type != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable; no CPU fallback')
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(config['seed'])
    model, geometry = model_builder()
    model = model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    geometry = geometry.to(device) if geometry is not None else None
    init_digest = _weight_digest(model.state_dict())
    info = dict(schema_version=1, signature=signature, variant=name,
                initial_weights_sha256=init_digest,
                base_checkpoint_sha256=binding['base_checkpoint_sha256'], base_epoch=32,
                architecture=binding['architecture'], extension=binding['extension'],
                parameters=sum(p.numel() for p in model.parameters()),
                pretrained_weights_used=True, optimizer_initialization='fresh_AdamW_all_parameters',
                auxiliary_condition_policy='subject_uniform_then_train_row_uniform')
    info_path = destination / 'model_info.json'
    other_name = 'targeted' if name == 'control' else 'control'
    other_info = output / other_name / 'model_info.json'
    if other_info.exists():
        other = _read(other_info)
        _require(other['signature'] == signature and other['initial_weights_sha256'] == init_digest
                 and other['base_checkpoint_sha256'] == binding['base_checkpoint_sha256'],
                 'Matched arms must start from identical independent base weights')
    if info_path.exists():
        _require(_read(info_path) == info, 'Fixed base weights or arm metadata changed')
    else:
        atomic_json(info_path, info)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                  weight_decay=config['weight_decay'])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda',
                                 init_scale=config['amp_initial_scale'],
                                 growth_interval=config['amp_growth_interval'])
    noise_generator = torch.Generator(device=device).manual_seed(config['seed'] + 1)
    auxiliary_generator = torch.Generator(device=device).manual_seed(config['seed'] + 2)
    condition_generator = torch.Generator(device='cpu').manual_seed(config['seed'] + 3)
    labels = np.asarray(data.train.subject_indices)
    _require(labels.shape == (len(data.train),) and len(labels) > 0 and labels.dtype.kind in 'iu',
             'Invalid TRAIN subject metadata')
    groups = [np.flatnonzero(labels == subject) for subject in np.unique(labels)]
    state = dict(schema_version=1, signature=signature, reference_sha256=reference_sha, variant=name,
                 config_signature=_signature(config), initial_weights_sha256=init_digest,
                 phase='training', current_epoch=1, cursor=0, train_samples=0,
                 optimizer_updates=0, train_flow_sum=0., train_aux_sum=0., train_total_sum=0.,
                 grouped_batches=0, auxiliary_batches=0, epoch_active_seconds=0., history=[],
                 best_weights=None, best_flow_epoch=None, best_validation_flow_mse=None,
                 auxiliary_condition_policy='subject_uniform_then_train_row_uniform',
                 numeric_policy=dict(mode='float16' if device.type == 'cuda' else 'float32',
                     min_scale=1., max_attempts=max(2, math.ceil(math.log2(config['amp_initial_scale'])) + 2),
                     bf16_supported=False), numeric_events=[], created_at_utc=_utc())
    latest = destination / 'latest.pt'
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        state = _resume_state(saved, signature, reference_sha, name, init_digest, config, data.train)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        noise_generator.set_state(saved['noise_generator'].cpu())
        auxiliary_generator.set_state(saved['auxiliary_generator'].cpu())
        condition_generator.set_state(saved['auxiliary_condition_generator'].cpu())
        _restore_rng(saved['rng'])
        del saved
    last_save_work = cooling.snapshot()['total_work_seconds']
    checkpoint_safe = True

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def save():
        nonlocal last_save_work
        _require(checkpoint_safe, 'Refusing to checkpoint a possibly partial optimizer update')
        sync()
        _atomic_torch_save(latest, dict(state=state, model=model.state_dict(),
            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
            noise_generator=noise_generator.get_state(), auxiliary_generator=auxiliary_generator.get_state(),
            auxiliary_condition_generator=condition_generator.get_state(), rng=_capture_rng()))
        atomic_json(destination / 'history.json', state['history'])
        atomic_json(destination / 'progress.json', dict(signature=signature, variant=name,
            phase=state['phase'], current_epoch=state['current_epoch'], next_batch=state['cursor'],
            train_samples=state['train_samples'], optimizer_updates=state['optimizer_updates'],
            numeric_policy=state['numeric_policy'], numeric_retries=len(state['numeric_events']),
            best_flow_epoch=state['best_flow_epoch'], max_epochs=10, early_stopping=False,
            updated_at_utc=_utc()))
        last_save_work = cooling.snapshot()['total_work_seconds']
        cooling.flush()

    def boundary():
        sync()
        if cancelled():
            raise KeyboardInterrupt
        cooling.check(before_rest=save)
        if cooling.snapshot()['total_work_seconds'] - last_save_work >= 300:
            save()

    def weights_checkpoint(filename, epoch, weights, role):
        path = destination / filename
        metadata = dict(schema_version=1, signature=signature, reference_sha256=reference_sha,
            variant=name, epoch=epoch, base_epoch=32,
            base_checkpoint_sha256=binding['base_checkpoint_sha256'],
            architecture=binding['architecture'], extension=binding['extension'],
            parent_training_signature=binding['parent_training_signature'],
            normalization_sha256=binding['normalization_sha256'],
            split_input_sha256=binding['split_input_sha256'],
            objective='conditional_linear_path_flow_matching', checkpoint_role=role,
            initial_weights_sha256=init_digest)
        if path.exists():
            old = torch.load(path, map_location='cpu', weights_only=True)
            _require({k: old[k] for k in metadata} == metadata and
                     _weight_digest(old['model']) == _weight_digest(weights),
                     f'Existing weights differ: {filename}')
        else:
            _atomic_torch_save(path, dict(metadata, model=weights))

    def numeric_event(event):
        record = dict(event, epoch=state['current_epoch'], batch=state['cursor'],
                      optimizer_updates=state['optimizer_updates'], recorded_at_utc=_utc())
        state['numeric_events'].append(record)
        directory = destination / 'numeric_events'
        directory.mkdir(exist_ok=True)
        atomic_json(directory / f'event_{time.time_ns()}.json', record)
        print(f'{name}: numeric recovery at epoch {state["current_epoch"]}, '
              f'batch {state["cursor"]}: {event["reason"]}; replay same batch.', flush=True)

    def estimate():
        history = state['history']
        if not history:
            return
        seconds = statistics.median(row['training_active_seconds'] + row['validation_active_seconds']
                                     for row in history[-5:])
        remaining = max(0, 10 - len(history))
        atomic_json(destination / 'time_estimate.json', dict(signature=signature, variant=name,
            completed_epochs=len(history), median_epoch_compute_seconds=seconds,
            remaining_epochs=remaining, remaining_compute_hours=remaining * seconds / 3600,
            remaining_hours_with_approximate_rests=remaining * seconds / 3600 * 7 / 6,
            excludes=['quality generation after training', 'checkpoint saving', 'offline time'],
            early_stopping=False, updated_at_utc=_utc()))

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
                    use_auxiliary = state['cursor'] % 16 == 0
                    weight = .05 * min(1., epoch / 2.)
                    checkpoint_safe = False

                    def objective(precision):
                        scalar_t = torch.rand((), device=device, generator=noise_generator)
                        t = scalar_t.expand(len(eeg))
                        noise = torch.randn(eeg.shape, device=device, generator=noise_generator)
                        x = (1 - scalar_t) * noise + scalar_t * eeg
                        with torch.autocast(device_type=device.type, dtype=torch.float16,
                                            enabled=device.type == 'cuda' and precision == 'float16'):
                            prediction = model(x, t, gaze, subjects)
                        flow = (prediction.float() - (eeg - noise)).square().mean()
                        auxiliary = flow.new_zeros(())
                        if use_auxiliary:
                            positions = _subject_uniform_positions(groups, condition_generator)
                            aeeg, agaze, asubjects = _tensor_batch(data.train, positions, device)
                            batch = dict(eeg=aeeg, xy=agaze, subject_index=asubjects,
                                         train_positions=positions)
                            with torch.autocast(device_type=device.type, enabled=False):
                                auxiliary = aux_loss(model, batch, geometry, auxiliary_generator, 16)
                            _require(isinstance(auxiliary, torch.Tensor) and auxiliary.numel() == 1,
                                     'Auxiliary callback must return a scalar tensor')
                        loss = flow + weight * auxiliary
                        return loss, tuple(float(v.detach().item()) for v in (flow, auxiliary, flow.new_zeros(()), loss))

                    try:
                        values, diagnostics = stable_step(model, optimizer, scaler, objective,
                            (noise_generator, auxiliary_generator, condition_generator),
                            max_norm=config['gradient_clip_norm'], policy=state['numeric_policy'],
                            event_callback=numeric_event, cancelled=cancelled)
                    except NumericRecoveryError as exc:
                        checkpoint_safe = True
                        save()
                        atomic_json(destination / 'numeric_failure.json', dict(signature=signature,
                            epoch=epoch, batch=state['cursor'], diagnostics=exc.diagnostics,
                            saved_before_failed_batch=True))
                        raise
                    except KeyboardInterrupt as exc:
                        checkpoint_safe = bool(getattr(exc, 'safe_to_checkpoint', False))
                        raise
                    sync()
                    state['cursor'] += 1
                    state['train_samples'] += len(eeg)
                    state['optimizer_updates'] += 1
                    state['grouped_batches'] += int(grouped)
                    state['auxiliary_batches'] += int(use_auxiliary)
                    for key, value in zip(('train_flow_sum', 'train_aux_sum', 'train_total_sum'),
                                          (values[0], values[1], values[3])):
                        state[key] += value * len(eeg)
                    state['epoch_active_seconds'] += time.perf_counter() - tick
                    state['last_numeric_step'] = diagnostics
                    checkpoint_safe = True
                    del objective, eeg, gaze, subjects
                    if state['cursor'] % 250 == 0:
                        print(f'{name} epoch {epoch}/10: {state["train_samples"]}/{len(data.train)} rows', flush=True)
                    boundary()
                _require(state['train_samples'] == len(data.train), 'Incomplete TRAIN epoch')
                state['phase'] = 'validation'
                save()
            if state['phase'] == 'validation':
                started = cooling.snapshot()['total_work_seconds']
                value = _validation_fp32(model, data.validation, config, device, boundary)
                duration = cooling.snapshot()['total_work_seconds'] - started
                improved = state['best_validation_flow_mse'] is None or value < state['best_validation_flow_mse']
                if improved:
                    state['best_validation_flow_mse'] = value
                    state['best_flow_epoch'] = epoch
                    state['best_weights'] = _cpu_weights(model)
                state['history'].append(dict(epoch=epoch,
                    training_flow_mse=state['train_flow_sum'] / state['train_samples'],
                    training_feature_energy_score_sparse_average=state['train_aux_sum'] / state['train_samples'],
                    training_total_loss=state['train_total_sum'] / state['train_samples'],
                    auxiliary_weight=.05 * min(1., epoch / 2.), auxiliary_batches=state['auxiliary_batches'],
                    grouped_batches=state['grouped_batches'], optimizer_updates=state['optimizer_updates'],
                    validation_flow_mse=value, improved_flow_diagnostic=improved,
                    training_active_seconds=state['epoch_active_seconds'], validation_active_seconds=duration,
                    numeric_retries_cumulative=len(state['numeric_events']),
                    validation_precision='float32', validation_noise='fixed_CPU_generator_each_epoch',
                    auxiliary_precision='float32', auxiliary_rollout_steps=16, early_stopping=False))
                state['phase'] = 'epoch_artifacts'
                save()
            if state['phase'] == 'epoch_artifacts':
                if epoch in (5, 10):
                    weights_checkpoint(f'milestone_epoch_{epoch:03d}.pt', epoch, _cpu_weights(model), 'fixed_epoch')
                    if quality_callback is not None:
                        quality_callback(model, epoch, destination, boundary)
                _check_current_files(root, binding)
                estimate()
                print(f'{name}: epoch {epoch}/10 complete; '
                      f'validation flow={state["history"][-1]["validation_flow_mse"]:.6f}.', flush=True)
                if epoch == 10:
                    state['phase'] = 'finalizing'
                else:
                    state.update(phase='training', current_epoch=epoch + 1, cursor=0, train_samples=0,
                        train_flow_sum=0., train_aux_sum=0., train_total_sum=0., grouped_batches=0,
                        auxiliary_batches=0, epoch_active_seconds=0.)
                save()
            if state['phase'] == 'finalizing':
                weights_checkpoint('terminal.pt', 10, _cpu_weights(model), 'prespecified_primary_epoch_10')
                weights_checkpoint('best_flow.pt', state['best_flow_epoch'], state['best_weights'],
                                   'validation_flow_diagnostic_only')
                state['phase'] = 'finished'
                save()
        _check_current_files(root, binding)
        artifacts = list(destination.glob('*.pt')) + [info_path, destination / 'history.json',
                                                    destination / 'time_estimate.json']
        artifacts += list((destination / 'numeric_events').glob('*.json'))
        result = dict(schema_version=1, signature=signature, reference_sha256=reference_sha,
            variant=name, status='completed', completed_epochs=10, terminal_epoch=10,
            best_flow_epoch=state['best_flow_epoch'], best_validation_flow_mse=state['best_validation_flow_mse'],
            optimizer_updates=state['optimizer_updates'], history=state['history'],
            initial_weights_sha256=init_digest, base_checkpoint_sha256=binding['base_checkpoint_sha256'],
            base_epoch=32, numeric_policy=state['numeric_policy'], numeric_retries=len(state['numeric_events']),
            stop_reason='prespecified_ten_epochs', early_stopping=False,
            scientific_quality_selection_performed=False, primary_checkpoint='terminal.pt',
            inner_test_accessed=False, outer_validation_accessed=False, outer_test_accessed=False,
            artifact_sha256={p.relative_to(destination).as_posix(): _sha(p) for p in artifacts},
            finished_at_utc=_utc())
        atomic_json(destination / 'result.json', result)
        return result
    except KeyboardInterrupt:
        if checkpoint_safe:
            save()
        print(f'{name}: stopped; rerun the same command to resume from latest.pt.', flush=True)
        raise
    except BaseException as exc:
        atomic_json(destination / 'failure.json', dict(signature=signature, type=type(exc).__name__,
            message=str(exc), failed_at_utc=_utc(), resume_from='latest.pt',
            latest_preserved=True, automatic_retry=False))
        raise
