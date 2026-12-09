"""Versioned G8 statistics continuation with recorded same-batch numeric recovery.

The original run/code remain immutable. Only explicit manual launch opens TRAIN
and internal VALIDATION. All failed numerical attempts replay the same random
inputs and never count as optimizer updates or consume a training row.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path
import random
import shutil
import signal
import time

import numpy as np

from . import c_generator_g6_training as parent
from .c_generator_control import CoolingBudget, EarlyStopping, atomic_json
from .c_generator_training import (
    _atomic_torch_save, _check_current_files, _cpu_weights, _queue_lock,
    _read, _require, _sha, _signature, _tensor_batch, _utc,
)
from .c_generator_g6_training import (
    _capture_rng, _restore_rng, _weight_digest, epoch_batches,
    estimate_remaining, _runtime_settings, _completed as _parent_completed,
)

from . import c_generator_g8_training as original
from .c_generator_g8_training import (
    BASE_SHA, PARENT, VARIANTS, _build, _completed, _check_resume, _load_reference,
    _prediction, _quality, _statistics, _statistics_payload, _validation,
    _verify_bindings,
)
from .c_generator_g8_recovery_step import NumericRecoveryError, stable_step
from . import c_generator_g8_recovery_binding as recovery_binding

OUTPUT = 'artifacts/c_generator_g8_recovery_v1'
RECOVERY_FILES = (
    'src/eeg_gaze/c_generator_g8_recovery_training.py',
    'src/eeg_gaze/c_generator_g8_recovery_step.py',
    'src/eeg_gaze/c_generator_g8_recovery_binding.py',
    'scripts/c_36_resume_g8.py',
)

def _autocast(device, precision):
    import torch
    return torch.autocast(device_type=device.type,
        dtype=torch.bfloat16 if precision == 'bfloat16' else torch.float16,
        enabled=device.type == 'cuda' and precision != 'float32')


def _rollout(model, noise, gaze, subjects, steps, precision):
    """Same Euler objective, including the requested precision in recomputation."""
    import torch
    from torch.utils.checkpoint import checkpoint
    state = noise.float()
    for index in range(steps):
        t = torch.full((len(noise),), index / steps, device=noise.device)

        def update(current, condition, identity, time_value=t):
            with _autocast(current.device, precision):
                velocity = model(current, time_value, condition, identity)
            return current + velocity.float() / steps

        state = checkpoint(update, state, gaze, subjects,
                           use_reentrant=False, preserve_rng_state=True)
    return state


def _auxiliary(model, eeg, gaze, subjects, scale, geometry, *, generator,
               steps, context, config, precision):
    import torch
    from .c_generator_g6_distribution import signal_features, balanced_features, feature_energy_score
    from .c_generator_g8_statistics import BoundStatisticsFlow
    row = torch.randint(len(eeg), (1,), device=eeg.device, generator=generator)
    condition, identity = gaze[row].repeat(2, 1), subjects[row].repeat(2)
    with torch.no_grad():
        statistics = context['prior'].sample(condition, identity, generator=generator) if context else None
    noise = torch.randn((2, *eeg.shape[1:]), device=eeg.device, generator=generator)
    bound = BoundStatisticsFlow(model, statistics) if context else model
    fake = _rollout(bound, noise, condition, identity, steps, precision)
    real_features = balanced_features(signal_features(eeg[row].detach(), geometry), scale, eeg.shape[1])
    fake_features = balanced_features(signal_features(fake, geometry), scale, eeg.shape[1])
    energy = feature_energy_score(real_features, fake_features[:1], fake_features[1:])
    if context is None:
        return energy, eeg.new_zeros(())
    discrepancy = (_statistics(fake, geometry, context) - statistics.detach()).square()
    c = eeg.shape[1]
    consistency = sum(v.mean() for v in discrepancy.split((c, 5*c, 10), -1)) / 3
    return energy, consistency


def _validation_safe(model, view, config, device, boundary, geometry, context, precision):
    """Original fixed-noise diagnostic, using the current recorded precision."""
    import torch
    generator = torch.Generator(device='cpu').manual_seed(config['validation_seed'])
    model.eval()
    total, count = 0., 0
    with torch.inference_mode():
        for start in range(0, len(view), config['validation_batch_size']):
            boundary()
            eeg, gaze, subjects = _tensor_batch(view, range(start, min(start+config['validation_batch_size'], len(view))), device)
            t = torch.rand((len(eeg),), generator=generator).to(device)
            noise = torch.randn(eeg.shape, generator=generator).to(device)
            x = (1-t[:,None,None])*noise + t[:,None,None]*eeg
            with _autocast(device, precision):
                prediction = _prediction(model, x, t, gaze, subjects, eeg, geometry, context)
            value = float((prediction.float()-(eeg-noise)).square().mean().item())
            _require(math.isfinite(value), 'Nonfinite validation objective; checkpoint preserved')
            total += value*len(eeg)
            count += len(eeg)
    _require(count == len(view), 'Incomplete validation')
    return total/count


def _train_one(root, output, name, data, panel, reference, reference_sha, config,
               binding, signature, cooling, cancelled, *, device_name='cuda', context=None):
    import torch
    from .c_generator_g6_distribution import distribution_regularization, auxiliary_due, auxiliary_weight
    destination = output / name
    destination.mkdir(exist_ok=True)
    done = _completed(destination, signature, reference_sha)
    if done is not None:
        print(f'{name}: already complete; no training repeated.', flush=True)
        return done
    _require(name in VARIANTS, 'Unknown G8 variant')
    _require((context is not None) == (name == 'g8_statistics'), 'Statistics context missing or unexpected')
    device = torch.device(device_name)
    model, geometry = _build(root, config, binding, len(data.spec.subject_to_index), device)
    init_digest = _weight_digest(model.state_dict())
    info = dict(signature=signature, variant=name, architecture=config['architecture'],
        parameters=sum(p.numel() for p in model.parameters()), initial_weights_sha256=init_digest,
        pretrained_weights_used=True, base_epoch=30, base_checkpoint_sha256=BASE_SHA,
        extension=config['variants'][name]['extension'], extra_pilot_optimizer_updates=0)
    info_path = destination / 'model_info.json'
    if info_path.exists():
        _require(_read(info_path) == info, 'Model initialization changed')
    else:
        atomic_json(info_path, info)
    base_parameters = [p for key,p in model.named_parameters() if not key.startswith('g8_')]
    extension_parameters = [p for key,p in model.named_parameters() if key.startswith('g8_')]
    _require(bool(base_parameters) and bool(extension_parameters), 'Expected both pretrained and new parameters')
    optimizer = torch.optim.AdamW([dict(params=base_parameters, lr=config['learning_rate']),
        dict(params=extension_parameters, lr=config['extension_learning_rate'])], weight_decay=config['weight_decay'])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda',
        init_scale=config['amp_initial_scale'], growth_interval=config['amp_growth_interval'])
    noise_generator = torch.Generator(device=device).manual_seed(config['seed'] + 1)
    auxiliary_generator = torch.Generator(device=device).manual_seed(config['seed'] + 2)
    geometry = geometry.to(device)
    if context is not None:
        context = dict(context, mean=torch.as_tensor(context['mean'], device=device, dtype=torch.float32),
                       scale=torch.as_tensor(context['scale'], device=device, dtype=torch.float32))
    feature_scale = torch.as_tensor(reference['feature_scale'], device=device, dtype=torch.float32)
    latest = destination / 'latest.pt'
    state = dict(signature=signature, reference_sha256=reference_sha, variant=name,
        phase='training', current_epoch=1, cursor=0, train_samples=0, optimizer_updates=0,
        train_flow_sum=0.0, train_aux_sum=0.0, train_consistency_sum=0.0, train_total_sum=0.0, grouped_batches=0, auxiliary_batches=0,
        epoch_active_seconds=0.0, history=[], stopping=EarlyStopping(max_epochs=config['max_epochs'],
            min_epochs=config['min_epochs'], patience=config['patience'], min_delta=config['min_delta']).state_dict(),
        prior_certificate_sha256=None if context is None else context['certificate_sha256'],
        best_weights=None, stop_reason=None, created_at_utc=_utc())
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        previous = saved['state']
        _require(previous['signature'] == signature and previous['reference_sha256'] == reference_sha and
                 previous['variant'] == name, 'Checkpoint does not belong to this run/reference')
        _check_resume(previous, name, signature, reference_sha, config, len(data.train))
        _require(previous['prior_certificate_sha256'] == state['prior_certificate_sha256'], 'Prior changed on resume')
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
    policy = state.setdefault('numeric_policy', dict(mode='float16' if device.type == 'cuda' else 'float32',
        min_scale=1., max_attempts=8, bf16_supported=device.type == 'cuda' and torch.cuda.is_bf16_supported()))
    state.setdefault('numeric_events', [])
    state.setdefault('recovery_start', dict(epoch=state['current_epoch'], cursor=state['cursor'],
                                           optimizer_updates=state['optimizer_updates']))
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
            stopping=state['stopping'], numeric_policy=state['numeric_policy'],
            numeric_retries=len(state['numeric_events']), updated_at_utc=_utc()))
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
            variant=name, epoch=epoch, base_epoch=30, architecture=config['architecture'],
            extension=config['variants'][name]['extension'], model=weights,
            statistics=None if context is None else _statistics_payload(context, config),
            objective='conditional_linear_path_flow_matching'))

    def numeric_event(event):
        record = dict(event, epoch=state['current_epoch'], batch=state['cursor'],
                      optimizer_updates=state['optimizer_updates'], recorded_at_utc=_utc())
        state['numeric_events'].append(record)
        # Separate immutable event files retain failed-attempt diagnostics even on interruption.
        directory = destination/'numeric_events'
        directory.mkdir(exist_ok=True)
        atomic_json(directory/f'event_{time.time_ns()}.json', record)
        print(f'Numeric recovery: epoch={state["current_epoch"]}, batch={state["cursor"]}; '
              f'{event}. Replaying the same batch without an optimizer update.', flush=True)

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
                    use_auxiliary = auxiliary_due(config['distribution'], epoch, state['cursor'])

                    def objective(precision):
                        scalar_t = torch.rand((), device=device, generator=noise_generator)
                        t = scalar_t.expand(len(eeg))
                        noise = torch.randn(eeg.shape, device=device, generator=noise_generator)
                        x = (1 - scalar_t) * noise + scalar_t * eeg
                        with _autocast(device, precision):
                            prediction = _prediction(model, x, t, gaze, subjects, eeg, geometry, context)
                        flow_loss = (prediction.float() - (eeg - noise)).square().mean()
                        aux, consistency = flow_loss.new_zeros(()), flow_loss.new_zeros(())
                        if use_auxiliary:
                            aux, consistency = _auxiliary(model, eeg, gaze, subjects, feature_scale, geometry,
                                generator=auxiliary_generator, steps=config['distribution']['rollout_steps'],
                                context=context, config=config, precision=precision)
                        weight = auxiliary_weight(config['distribution'], epoch)
                        consistency_weight = config['statistics']['consistency_weight'] * weight / config['distribution']['weight']
                        loss = flow_loss + weight * aux + consistency_weight * consistency
                        return loss, tuple(float(v.detach().item()) for v in (flow_loss, aux, consistency, loss))

                    try:
                        values, diagnostics = stable_step(model, optimizer, scaler, objective,
                            (noise_generator, auxiliary_generator), max_norm=config['gradient_clip_norm'],
                            policy=policy, event_callback=numeric_event, cancelled=cancelled)
                    except NumericRecoveryError as exc:
                        # The helper guarantees no update and restores pre-batch RNG/buffers.
                        checkpoint_safe = True
                        save()
                        atomic_json(destination/'numeric_failure.json', dict(epoch=epoch, batch=state['cursor'],
                            auxiliary_active=use_auxiliary, diagnostics=exc.diagnostics, saved_before_failed_batch=True))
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
                    for key, value in zip(('train_flow_sum', 'train_aux_sum', 'train_consistency_sum', 'train_total_sum'), values):
                        state[key] += value * len(eeg)
                    state['epoch_active_seconds'] += time.perf_counter() - tick
                    checkpoint_safe = True
                    state['last_numeric_step'] = diagnostics
                    del objective, eeg, gaze, subjects
                    if state['cursor'] % 250 == 0:
                        print(f'{name} epoch {epoch}/{config['max_epochs']}: {state["train_samples"]}/{len(data.train)} rows', flush=True)
                    boundary()
                _require(state['train_samples'] == len(data.train), 'Incomplete training epoch')
                state['phase'] = 'validation'
                save()
            if state['phase'] == 'validation':
                started = cooling.snapshot()['total_work_seconds']
                val = _validation_safe(model, data.validation, config, device, boundary, geometry, context, policy['mode'])
                validation_seconds = cooling.snapshot()['total_work_seconds'] - started
                decision = stopping.observe(epoch, val)
                if decision['improved']:
                    state['best_weights'] = _cpu_weights(model)
                state['history'].append(dict(epoch=epoch,
                    training_flow_mse=state['train_flow_sum'] / state['train_samples'],
                    training_feature_energy_score_sparse_average=state['train_aux_sum'] / state['train_samples'],
                    training_total_loss=state['train_total_sum'] / state['train_samples'],
                    training_statistics_consistency_sparse_average=state['train_consistency_sum']/state['train_samples'],
                    validation_uses_observed_statistics=context is not None,
                    validation_precision=policy['mode'], numeric_retries_cumulative=len(state['numeric_events']),
                    validation_flow_mse=val, training_active_seconds=state['epoch_active_seconds'],
                    validation_active_seconds=validation_seconds, optimizer_updates=state['optimizer_updates'],
                    grouped_batches=state['grouped_batches'], auxiliary_batches=state['auxiliary_batches'], **decision))
                state['stop_reason'] = decision['reason']
                state['phase'] = 'quality'
                print(f'{name} epoch {epoch}/{config['max_epochs']} | train_flow={state["history"][-1]["training_flow_mse"]:.6f} '
                      f'val_flow={val:.6f} best_epoch={stopping.best_epoch} '
                      f'patience={stopping.bad_epochs}/{config['patience']} (after {config['min_epochs']})', flush=True)
                save()
            if state['phase'] == 'quality':
                if epoch in config['quality']['epochs'] or state['stop_reason']:
                    path = destination / f'milestone_epoch_{epoch:03d}.pt'
                    if not path.exists():
                        weights_checkpoint(path, epoch, _cpu_weights(model))
                    _quality(model, epoch, panel, data, config, device, destination, signature, boundary, context)
                _check_current_files(root, binding)
                estimate = estimate_remaining(state['history'], config)
                atomic_json(destination / 'time_estimate.json', estimate)
                print(f'{name}: measured train+validation {estimate["median_epoch_compute_seconds"]:.1f}s/epoch; '
                      f'to cap {estimate["remaining_to_cap_compute_hours"]:.2f} compute hours, before diagnostics/rests.', flush=True)
                if state['stop_reason']:
                    state['phase'] = 'final_quality'
                else:
                    state.update(phase='training', current_epoch=epoch + 1, cursor=0, train_samples=0,
                        train_flow_sum=0., train_aux_sum=0., train_consistency_sum=0., train_total_sum=0., grouped_batches=0, auxiliary_batches=0, epoch_active_seconds=0.)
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
                             destination, signature, lambda: boundary(False), context)
                finally:
                    model.load_state_dict(terminal)
                    checkpoint_safe = True
                    del terminal
                state['phase'] = 'finished'
                save()
        _verify_bindings(root, binding)
        artifact_paths = list(destination.glob('*.pt')) + list((destination / 'quality').glob('epoch_*.json'))
        artifact_paths += [info_path, destination / 'time_estimate.json', destination / 'history.json']
        artifact_paths += list((destination/'numeric_events').glob('*.json'))
        result = dict(signature=signature, reference_sha256=reference_sha, variant=name, status='completed',
            completed_epochs=stopping.epoch, best_flow_epoch=stopping.best_epoch,
            best_validation_flow_mse=stopping.best_loss, stop_reason=state['stop_reason'],
            optimizer_updates=state['optimizer_updates'], history=state['history'],
            initial_weights_sha256=init_digest, scientific_quality_selection_performed=False,
            continuation=True, recovery_lineage=state.get('recovery_lineage'),
            recovery_start=state['recovery_start'], numeric_policy=policy,
            numeric_retries=len(state['numeric_events']),
            base_checkpoint_sha256=BASE_SHA, prior_certificate_sha256=state['prior_certificate_sha256'],
            validation_flow_note='observed statistics diagnostic, not comparable to unconditional-statistics flow'
                if context is not None else 'ordinary gaze/identity-conditioned flow',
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


def preflight(root):
    """Verify original state and runtime without reading EEG or creating output."""
    from .c_generator_pilot import _runtime_identity
    root = Path(root).resolve()
    config, binding = recovery_binding.prepare(root, RECOVERY_FILES)
    runtime = _runtime_identity('cuda')
    _require(runtime == binding['runtime'], 'Runtime differs from the original G8 run')
    free = shutil.disk_usage(root).free
    checkpoint = root/original.OUTPUT/'g8_statistics/latest.pt'
    import torch
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = saved['state']
    resume = dict(epoch=state['current_epoch'], completed_batches=state['cursor'],
                  train_samples=state['train_samples'], optimizer_updates=state['optimizer_updates'])
    own = root/OUTPUT/'g8_statistics/latest.pt'
    if own.exists():
        continued = torch.load(own, map_location='cpu', weights_only=True)['state']
        _require(continued['signature'] == _signature(binding), 'Existing recovery checkpoint signature differs')
        resume = dict(epoch=continued['current_epoch'], completed_batches=continued['cursor'],
            train_samples=continued['train_samples'], optimizer_updates=continued['optimizer_updates'])
    return dict(status='ready' if free >= 4*1024**3 else 'needs_disk_space',
        output=str(root/OUTPUT), resume=resume, original_run_preserved=True,
        other_variants_retrained=False, prior_retrained=False, eeg_rows_read=0,
        optimizer_updates_performed=0, creates_training_directory=False,
        bf16_supported=torch.cuda.is_bf16_supported(), runtime=runtime,
        recovery_signature=_signature(binding), free_bytes=free)


def run_recovery(root):
    """Explicitly continue the single interrupted model, retaining all counters."""
    import torch
    from .c_generator_pilot import _runtime_identity
    from .c_generator_training_data import open_training_data
    root = Path(root).resolve()
    output = root/OUTPUT
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(), 'Unsafe recovery output')
    _require(shutil.disk_usage(root).free >= 4*1024**3, 'At least four GiB free disk required')
    stopped = [False]

    def stop(signum, frame):
        stopped[0] = True
        print('Stop requested: save at a safe batch boundary.', flush=True)

    previous = signal.signal(signal.SIGINT, stop)
    try:
        # The original lock prevents concurrent use of the superseded launcher.
        # It changes no original artifact, and the old lock file is retained.
        with _queue_lock(root/original.OUTPUT), _queue_lock(output):
            config, binding = recovery_binding.prepare(root, RECOVERY_FILES)
            _runtime_settings(config)
            _require(_runtime_identity('cuda') == binding['runtime'], 'Runtime differs from the original G8 run')
            signature = recovery_binding.initialize(root, output, binding)
            reference, ref_sha = _load_reference(root)
            done = _completed(output/'g8_statistics', signature, ref_sha)
            if done is not None:
                print('G8 statistics continuation is already complete; no training repeated.', flush=True)
                return done
            cooling = CoolingBudget(output/'cooling.json', config['work_seconds'], config['rest_seconds'],
                                    cancelled=lambda: stopped[0])
            try:
                cooling.check()
                context = recovery_binding.load_prior_context(root, output, binding, torch.device('cuda'))
                with open_training_data(root) as data:
                    _load_reference(root, data)
                    panel = data.choose_quality_positions(config['quality']['panel_count'], config['quality']['panel_seed'])
                    source = data.validation.source_indices[panel].tolist()
                    _require(_read(root/PARENT/'quality_panel.json')['source_indices'] == source,
                             'Diagnostic validation panel changed')
                    panel_info = dict(signature=signature, source_indices=source, validation_positions=panel.tolist())
                    panel_path = output/'quality_panel.json'
                    if panel_path.exists():
                        _require(_read(panel_path) == panel_info, 'Recovery panel binding changed')
                    else:
                        atomic_json(panel_path, panel_info)
                    current = dict(config, variant='g8_statistics',
                        **{k: config['variants']['g8_statistics'][k] for k in ('min_epochs','max_epochs')})
                    result = _train_one(root, output, 'g8_statistics', data, panel, reference, ref_sha,
                        current, binding, signature, cooling, lambda: stopped[0], context=context)
                    cooling.finish()
                    atomic_json(output/'summary.json', dict(status='completed', signature=signature,
                        models=[result], original_completed_variants=['g8_spectral','g8_memory'],
                        original_output=original.OUTPUT, continuation=True, prior_retrained=False,
                        inner_test_accessed=False, outer_validation_accessed=False, outer_test_accessed=False,
                        predictors_trained=False, bulk_generation_performed=False,
                        scientific_quality_selection_performed=False, finished_at_utc=_utc()))
                    return result
            finally:
                cooling.flush()
    finally:
        signal.signal(signal.SIGINT, previous)


