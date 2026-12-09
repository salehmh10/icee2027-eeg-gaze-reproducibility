"""Three independent G6 warm-start extensions; no work happens on import.

The waveform loop retains G6's batch-boundary resume and separate RNG streams.
Only inner TRAIN / VALIDATION are accessible. Existing artifacts are immutable.
Statistics-conditioned validation flow is an oracle-statistics diagnostic;
free generation ALWAYS samples statistics from the frozen learned prior.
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

CONFIG = 'configs/c_generator_g8_training_v1.json'
OUTPUT = 'artifacts/c_generator_g8_training_v1'
PARENT = 'artifacts/c_generator_g6_training_v1'
BASE_SHA = 'a2461e591afaf44510e861e05f80428c5eaca18640300b452fe98d1e2139e140'
VARIANTS = ('g8_spectral', 'g8_memory', 'g8_statistics')
CODE_FILES = tuple(dict.fromkeys((*parent.CODE_FILES, CONFIG, 'scripts/c_35_train_g8.py',
    'src/eeg_gaze/c_generator_g8_model.py', 'src/eeg_gaze/c_generator_g8_statistics.py',
    'src/eeg_gaze/c_generator_g8_quality.py', 'src/eeg_gaze/c_generator_validation_metrics.py',
    'src/eeg_gaze/c_generator_g8_prior_training.py', 'src/eeg_gaze/c_generator_g8_training.py')))


def _config(root):
    c = _read(root / CONFIG)
    _require(c['schema_version'] == 1 and c['models_in_order'] == list(VARIANTS), 'Unknown G8 queue')
    _require(c['base_checkpoint'] == PARENT + '/g6/milestone_epoch_030.pt'
             and c['base_checkpoint_sha256'] == BASE_SHA and c['base_epoch'] == 30,
             'All extensions must independently start from the chosen G6 epoch30')
    old = parent._config(root)
    for key in ('architecture', 'flow'):
        _require(c[key] == old[key], f'Frozen G6 {key} changed')
    _require((c['batch_size'], c['validation_batch_size'], c['precision']) == (4, 4, 'float16'),
             'Expected batch four and mixed precision')
    _require((c['work_seconds'], c['rest_seconds']) == (3600, 600), 'Expected hourly ten-minute cooling')
    _require(c['learning_rate_schedule'] == 'constant', 'Only constant learning rates supported')
    for key in ('learning_rate', 'extension_learning_rate', 'weight_decay', 'gradient_clip_norm',
                'amp_initial_scale', 'checkpoint_active_seconds'):
        _require(math.isfinite(c[key]) and c[key] > 0, f'Invalid {key}')
    _require(c['amp_growth_interval'] > 60 * math.ceil(9656 / 4), 'AMP scale growth must stay disabled')
    _require(set(c['variants']) == set(VARIANTS), 'Variant declarations differ')
    for name, v in c['variants'].items():
        _require(type(v['min_epochs']) is int and type(v['max_epochs']) is int
                 and 0 < v['min_epochs'] < v['max_epochs'], f'Invalid epoch budget: {name}')
    q = c['quality']
    _require(q['panel_count'] == 100 and q['sampling_steps'] == 50
             and q['panel_seed'] == old['quality']['panel_seed']
             and q['sampling_seed'] == old['quality']['sampling_seed']
             and q['automatic_scientific_checkpoint_selection'] is False,
             'Frozen development panel/sampling policy changed')
    d = c['distribution']
    for key in ('objective', 'reference_role', 'feature_scale_floor', 'weight_definition'):
        _require(d[key] == old['distribution'][key], f'Distribution semantics changed: {key}')
    _require(d['weight'] > 0 and d['ramp_epochs'] > 0 and d['every_batches'] > 0
             and d['rollout_steps'] > 0 and d['warmup_epochs'] >= 0, 'Invalid distribution schedule')
    _require(c['statistics']['prior_frozen_during_waveform_training'] is True
             and c['statistics']['consistency_weight'] >= 0, 'Invalid statistics protocol')
    return c


def _prepare(root):
    c = _config(root)
    _, old_binding = parent._prepare(root)
    manifest = _read(root / PARENT / 'manifest.json')
    old = manifest['contract']
    _require(_signature(old) == manifest['signature'], 'G6 training manifest changed')
    for key in ('architecture', 'geometry', 'normalization_sha256', 'source_archive_sha256', 'split_input_sha256'):
        _require(old[key] == old_binding[key], f'G6 frozen binding differs: {key}')
    for path, digest in old['code_sha256'].items():
        _require(_sha(root / path) == digest, f'Frozen G6 code changed: {path}')
    result = _read(root / PARENT / 'g6/result.json')
    _require(result['status'] == 'completed' and result['signature'] == manifest['signature']
             and result['artifact_sha256']['milestone_epoch_030.pt'] == BASE_SHA, 'G6 base certificate differs')
    bound = dict(old_binding['data_binding_sha256'])
    for relative in (PARENT+'/manifest.json', PARENT+'/g6/result.json', c['base_checkpoint'],
                     PARENT+'/feature_reference.npz', PARENT+'/feature_reference.json',
                     PARENT+'/quality_panel.json'):
        bound[relative] = _sha(root / relative)
    _require(bound[c['base_checkpoint']] == BASE_SHA, 'G6 epoch30 weights changed')
    import torch
    base = torch.load(root/c['base_checkpoint'], map_location='cpu', weights_only=True)
    ref = _read(root/PARENT/'feature_reference.json')
    _require(base['epoch']==30 and base['variant']=='g6' and base['signature']==manifest['signature']
             and base['architecture']==c['architecture'], 'G6 base checkpoint metadata differs')
    _require(ref['signature']==manifest['signature'] and ref['sha256']==base['reference_sha256']
             and ref['sha256']==result['reference_sha256']
             and bound[PARENT+'/feature_reference.npz']==ref['sha256'],
             'Feature reference is not the one bound into G6 epoch30')
    del base
    binding = dict(schema_version=1, config=c, architecture=c['architecture'], geometry=old['geometry'],
        code_sha256={p: _sha(root/p) for p in CODE_FILES}, data_binding_sha256=bound,
        parent_training_signature=manifest['signature'], base_checkpoint_sha256=BASE_SHA,
        normalization_sha256=old_binding['normalization_sha256'],
        source_archive_sha256=old_binding['source_archive_sha256'],
        split_input_sha256=old_binding['split_input_sha256'],
        scientific_scope=dict(train_count=9656, validation_count=2051, inner_test_accessed=False,
            outer_validation_accessed=False, outer_test_accessed=False, predictors_trained=False,
            bulk_generation_performed=False, pretrained_generator_weights_used=True,
            base_epoch=30, initialization='G6 weights; new extensions and optimizer initialized independently',
            automatic_scientific_checkpoint_selection=False))
    return c, binding


def _selected(variant):
    _require(variant == 'all' or variant in VARIANTS, 'Unknown variant')
    return list(VARIANTS) if variant == 'all' else [variant]


def preflight(root, variant='all'):
    root = Path(root).resolve()
    c, binding = _prepare(root)
    selected = _selected(variant)
    free = shutil.disk_usage(root).free
    return dict(status='ready' if free >= 4*1024**3 else 'needs_disk_space', variants=selected,
        base_epoch=30, metadata_signature=_signature(binding), output=str(root/OUTPUT),
        epoch_budgets={n: {k:c['variants'][n][k] for k in ('min_epochs','max_epochs')} for n in selected},
        free_bytes=free, required_free_bytes=4*1024**3, train_count=9656, validation_count=2051,
        eeg_rows_read=0, models_constructed=0, training_steps=0, creates_training_directory=False,
        test_accessed=False, work_seconds=3600, rest_seconds=600)


def _bind_manifest(root, output, contract):
    path = output/'manifest.json'
    signature = _signature(contract)
    if path.exists():
        saved = _read(path)
        _require(saved['signature'] == signature and saved['contract'] == contract,
                 'G8 code/config/data/runtime changed; preserve this run and use a new version')
        for relative, digest in contract['code_sha256'].items():
            _require(_sha(output/'source_snapshot'/relative) == digest, 'G8 source snapshot changed')
    else:
        _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Unbound G8 output already exists')
        for relative in contract['code_sha256']:
            target = output/'source_snapshot'/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/relative, target)
        atomic_json(path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
    return signature


def _verify_bindings(root, contract):
    _check_current_files(root, contract)
    for path, digest in contract['data_binding_sha256'].items():
        _require(_sha(root/path) == digest, f'Frozen G8 input changed: {path}')


def _completed(destination, signature, reference_sha):
    result_path = destination/'result.json'
    if result_path.exists():
        declared = _read(result_path)
        _require(declared['variant']==destination.name, 'Completed G8 variant differs')
        for relative in declared['artifact_sha256']:
            _require((destination/relative).resolve().is_relative_to(destination.resolve()),
                     'Completed artifact path escapes its variant directory')
    result = _parent_completed(destination, signature, reference_sha)
    if result is not None:
        _require(result['variant'] == destination.name and result['base_checkpoint_sha256'] == BASE_SHA,
                 'Completed G8 variant or base checkpoint differs')
        if destination.name == 'g8_statistics':
            certificate = destination.parent/'statistics_prior/certificate.json'
            _require(certificate.is_file() and _sha(certificate) == result['prior_certificate_sha256'],
                     'Completed G8 statistical prior certificate changed')
    return result


def _load_reference(root, data=None):
    path = root/PARENT/'feature_reference.npz'
    info = _read(root/PARENT/'feature_reference.json')
    manifest = _read(root/PARENT/'manifest.json')
    result = _read(root/PARENT/'g6/result.json')
    _require(_sha(path) == info['sha256'] and info['role'] == 'inner_train'
             and info['count'] == 9656 and not info['validation_used'] and not info['test_used'],
             'G6 TRAIN feature reference changed')
    _require(info['signature']==manifest['signature'] and info['sha256']==result['reference_sha256'],
             'TRAIN reference no longer belongs to G6 training')
    with np.load(path, allow_pickle=False) as stored:
        arrays = {k:stored[k].copy() for k in stored.files}
    if data is not None:
        _require(np.array_equal(arrays['source_indices'], data.train.source_indices), 'TRAIN reference rows changed')
    return arrays, info['sha256']


def _build(root, config, binding, subjects, device):
    import torch
    from .c_generator_g8_model import build_g8, load_g6_weights
    from .c_generator_pilot import _geometry
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    points, _ = _geometry(root, binding['geometry'])
    geometry = torch.as_tensor(points, dtype=torch.float32)
    name = config['variant']
    extension = config['variants'][name]['extension']
    if name == 'g8_statistics':
        from .c_generator_g8_statistics import build_statistics_g8
        model = build_statistics_g8(subjects, {**config['architecture'], **extension}, electrode_coordinates=geometry)
    else:
        model = build_g8(subjects, name, config['architecture'], electrode_coordinates=geometry, extension=extension)
    _require(_sha(root/config['base_checkpoint']) == binding['base_checkpoint_sha256'], 'G6 weights changed')
    base = torch.load(root/config['base_checkpoint'], map_location='cpu', weights_only=True)
    _require(base['epoch'] == 30 and base['signature'] == binding['parent_training_signature']
             and base['architecture'] == config['architecture'], 'G6 checkpoint identity differs')
    load_g6_weights(model, base['model'])
    return model.to(device), geometry


def _statistics(eeg, geometry, context):
    from .c_generator_g8_statistics import statistical_features
    return (statistical_features(eeg, geometry) - context['mean']) / context['scale']


def _prediction(model, x, t, gaze, subjects, eeg, geometry, context):
    if context is None:
        return model(x, t, gaze, subjects)
    statistics = _statistics(eeg.detach(), geometry, context).detach()
    return model(x, t, gaze, subjects, statistics=statistics)


def _auxiliary(model, eeg, gaze, subjects, scale, geometry, *, generator, steps, context, config):
    from .c_generator_g6_distribution import (distribution_regularization, differentiable_rollout,
        signal_features, balanced_features, feature_energy_score)
    if context is None:
        return distribution_regularization(model, eeg, gaze, subjects, scale, geometry,
                                           generator=generator, steps=steps), eeg.new_zeros(())
    import torch
    from .c_generator_g8_statistics import BoundStatisticsFlow
    row = torch.randint(len(eeg), (1,), device=eeg.device, generator=generator)
    condition, identity = gaze[row].repeat(2, 1), subjects[row].repeat(2)
    with torch.no_grad():
        statistics = context['prior'].sample(condition, identity, generator=generator)
    noise = torch.randn((2, *eeg.shape[1:]), device=eeg.device, generator=generator)
    fake = differentiable_rollout(BoundStatisticsFlow(model, statistics), noise, condition, identity, steps)
    real_features = balanced_features(signal_features(eeg[row].detach(), geometry), scale, eeg.shape[1])
    fake_features = balanced_features(signal_features(fake, geometry), scale, eeg.shape[1])
    energy = feature_energy_score(real_features, fake_features[:1], fake_features[1:])
    discrepancy = (_statistics(fake, geometry, context) - statistics.detach()).square()
    # Equal family weights: channel amplitude, five bands, broad spatial covariance.
    c = eeg.shape[1]
    consistency = sum(v.mean() for v in discrepancy.split((c, 5*c, 10), -1)) / 3
    return energy, consistency


def _validation(model, view, config, device, boundary, geometry=None, context=None):
    if context is None:
        return parent._validation(model, view, config, device, boundary)
    import torch
    generator = torch.Generator(device='cpu').manual_seed(config['validation_seed'])
    model.eval()
    total, count = 0., 0
    with torch.inference_mode():
        for start in range(0, len(view), config['validation_batch_size']):
            boundary()
            eeg, gaze, subjects = _tensor_batch(view, range(start, min(start+config['validation_batch_size'],len(view))), device)
            t = torch.rand((len(eeg),), generator=generator).to(device)
            noise = torch.randn(eeg.shape, generator=generator).to(device)
            x = (1-t[:,None,None])*noise + t[:,None,None]*eeg
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type=='cuda'):
                prediction = _prediction(model, x, t, gaze, subjects, eeg, geometry, context)
            value = float((prediction.float()-(eeg-noise)).square().mean().item())
            _require(math.isfinite(value), 'Nonfinite conditional validation loss')
            total += value*len(eeg); count += len(eeg)
    _require(count == len(view), 'Incomplete validation')
    return total/count


def _quality(model, epoch, panel, data, config, device, destination, signature, boundary, context=None):
    import torch
    from .c_generator_g5_model import flow_sample
    from .c_generator_g8_statistics import sample_statistics_g8
    from .c_generator_g8_quality import quality_metrics
    path = destination/'quality'/f'epoch_{epoch:03d}.json'
    source = data.validation.source_indices[panel].tolist()
    sampling = dict(method='flow_explicit_euler', time_start=0., time_end=1.,
        steps=config['quality']['sampling_steps'], precision='float32',
        noise_seed=config['quality']['sampling_seed'], batch_size=config['batch_size'], signal_clipping=False)
    if context is not None:
        sampling.update(statistics_seed=config['quality']['sampling_seed']+1000,
            statistics_source='frozen_prior_only', prior_certificate_sha256=context['certificate_sha256'])
    if path.exists():
        old = _read(path)
        _require(old['signature']==signature and old['epoch']==epoch and old['source_indices']==source
                 and old['sampling']==sampling, 'G8 quality report binding changed')
        return old
    batch = data.validation.get_batch(panel)
    generator = torch.Generator(device='cpu').manual_seed(config['quality']['sampling_seed'])
    stat_generator = torch.Generator(device=device).manual_seed(config['quality']['sampling_seed']+1000)
    noise = torch.randn(batch['eeg'].shape, generator=generator)
    generated = np.empty_like(batch['eeg'])
    for start in range(0, len(panel), config['batch_size']):
        end = min(start+config['batch_size'], len(panel))
        condition = torch.from_numpy(batch['xy'][start:end]).to(device)
        identity = torch.from_numpy(batch['subject_index'][start:end]).to(device)
        if context is None:
            samples = flow_sample(model, noise[start:end].to(device), condition, identity,
                                  steps=config['quality']['sampling_steps'], boundary=boundary)
        else:
            samples = sample_statistics_g8(model, context['prior'], noise[start:end].to(device), condition, identity,
                generator=stat_generator, steps=config['quality']['sampling_steps'], boundary=boundary)
        generated[start:end] = samples.cpu().numpy()
    std = np.asarray(data.normalization['eeg_std'])[None,:,None]
    mean = np.asarray(data.normalization['eeg_mean'])[None,:,None]
    metrics = quality_metrics(batch['eeg']*std+mean, generated*std+mean, batch['xy'], batch['subject_index'])
    report = dict(signature=signature, variant=destination.name, epoch=epoch, source_indices=source, sampling=sampling, metrics=metrics,
        automatic_checkpoint_selection=False, real_statistics_used_as_generation_condition=False, created_at_utc=_utc())
    atomic_json(path, report)
    return report


def _check_resume(state, name, signature, reference_sha, config, train_count):
    _require(state['signature']==signature and state['reference_sha256']==reference_sha and state['variant']==name,
             'Resume identity changed')
    epoch, cursor = state['current_epoch'], state['cursor']
    batches = math.ceil(train_count/config['batch_size'])
    _require(type(epoch) is int and 1<=epoch<=config['max_epochs'] and type(cursor) is int and 0<=cursor<=batches,
             'Invalid resume epoch/batch')
    _require(state['phase'] in ('training','validation','quality','final_quality','finished'), 'Invalid resume phase')
    _require(state['optimizer_updates']==(epoch-1)*batches+cursor, 'Resume optimizer counter differs')
    _require(0<=state['train_samples']<=train_count, 'Invalid sample count')
    if train_count % config['batch_size'] == 0:
        _require(state['train_samples']==cursor*config['batch_size'], 'Resume sample counter differs')
    if state['phase']!='training':
        _require(cursor==batches and state['train_samples']==train_count, 'Incomplete epoch at resume phase')
    completed = epoch if state['phase'] in ('quality','final_quality','finished') else epoch-1
    _require([r['epoch'] for r in state['history']]==list(range(1,completed+1)), 'Resume history differs')
    _require(state['stopping']['epoch']==completed, 'Resume stopping/history disagree')
    for key in ('max_epochs','min_epochs','patience','min_delta'):
        _require(state['stopping'][key]==config[key], f'Resume stopping policy differs: {key}')


# The batch-boundary waveform runner is below. Its state machine is adapted
# from the frozen G6 implementation, with explicit new model/loss hooks.


def _statistics_payload(context, config):
    import torch
    return dict(prior_model=_cpu_weights(context['prior']), prior_config=config['statistics']['prior'],
        feature_mean=torch.as_tensor(context['mean']).detach().cpu().clone(),
        feature_scale=torch.as_tensor(context['scale']).detach().cpu().clone(),
        certificate_sha256=context['certificate_sha256'], feature_dimension=int(len(context['mean'])),
        feature_definition='log_rms_then_five_log_bandpowers_then_asinh_four_mode_covariance',
        statistics_are_standardized=True, real_statistics_required_at_inference=False)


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
            variant=name, epoch=epoch, base_epoch=30, architecture=config['architecture'],
            extension=config['variants'][name]['extension'], model=weights,
            statistics=None if context is None else _statistics_payload(context, config),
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
                        prediction = _prediction(model, x, t, gaze, subjects, eeg, geometry, context)
                    flow_loss = (prediction.float() - (eeg - noise)).square().mean()
                    aux = flow_loss.new_zeros(())
                    consistency = flow_loss.new_zeros(())
                    use_auxiliary = auxiliary_due(config['distribution'], epoch, state['cursor'])
                    if use_auxiliary:
                        aux, consistency = _auxiliary(model, eeg, gaze, subjects, feature_scale, geometry,
                            generator=auxiliary_generator, steps=config['distribution']['rollout_steps'],
                            context=context, config=config)
                    weight = auxiliary_weight(config['distribution'], epoch)
                    consistency_weight = config['statistics']['consistency_weight'] * weight / config['distribution']['weight']
                    loss = flow_loss + weight * aux + consistency_weight * consistency
                    values = [float(v.detach().item()) for v in (flow_loss, aux, consistency, loss)]
                    _require(all(math.isfinite(v) for v in values), 'Nonfinite G8 objective; no silent retries')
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
                    for key, value in zip(('train_flow_sum', 'train_aux_sum', 'train_consistency_sum', 'train_total_sum'), values):
                        state[key] += value * len(eeg)
                    state['epoch_active_seconds'] += time.perf_counter() - tick
                    checkpoint_safe = True
                    del loss, flow_loss, aux, prediction, x, noise, eeg
                    if state['cursor'] % 250 == 0:
                        print(f'{name} epoch {epoch}/{config['max_epochs']}: {state["train_samples"]}/{len(data.train)} rows', flush=True)
                    boundary()
                _require(state['train_samples'] == len(data.train), 'Incomplete training epoch')
                state['phase'] = 'validation'
                save()
            if state['phase'] == 'validation':
                started = cooling.snapshot()['total_work_seconds']
                val = _validation(model, data.validation, config, device, boundary, geometry, context)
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
        result = dict(signature=signature, reference_sha256=reference_sha, variant=name, status='completed',
            completed_epochs=stopping.epoch, best_flow_epoch=stopping.best_epoch,
            best_validation_flow_mse=stopping.best_loss, stop_reason=state['stop_reason'],
            optimizer_updates=state['optimizer_updates'], history=state['history'],
            initial_weights_sha256=init_digest, scientific_quality_selection_performed=False,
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



def run_training_queue(root, variant='all'):
    from .c_generator_pilot import _geometry, _runtime_identity
    from .c_generator_training_data import open_training_data
    import torch
    root = Path(root).resolve()
    selected = _selected(variant)
    print('G8: verifying immutable G6 weights, code, split and normalization.', flush=True)
    config, binding = _prepare(root)
    _runtime_settings(config)
    contract = {**binding, 'runtime': _runtime_identity('cuda')}
    output = root/OUTPUT
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(), 'Unsafe G8 output')
    _require(shutil.disk_usage(root).free >= 4*1024**3, 'At least four GiB free disk required')
    stopped = [False]

    def stop(signum, frame):
        stopped[0] = True
        print('Stop requested: finish the current safe batch and save.', flush=True)

    previous = signal.signal(signal.SIGINT, stop)
    try:
        with _queue_lock(output):
            signature = _bind_manifest(root, output, contract)
            reference, ref_sha = _load_reference(root)
            completed = {name:_completed(output/name, signature, ref_sha) for name in VARIANTS}
            if all(completed[name] is not None for name in selected):
                print('Selected G8 runs are complete; no training repeated.', flush=True)
                return dict(status='already_complete', variants=selected,
                            models=[completed[n] for n in selected])
            cooling = CoolingBudget(output/'cooling.json', config['work_seconds'], config['rest_seconds'],
                                    cancelled=lambda: stopped[0])
            try:
                cooling.check()
                with open_training_data(root) as data:
                    _load_reference(root, data)
                    panel = data.choose_quality_positions(config['quality']['panel_count'], config['quality']['panel_seed'])
                    source = data.validation.source_indices[panel].tolist()
                    _require(_read(root/PARENT/'quality_panel.json')['source_indices']==source,
                             'Diagnostic validation panel changed')
                    panel_info = dict(signature=signature, source_indices=source, validation_positions=panel.tolist())
                    panel_path = output/'quality_panel.json'
                    if panel_path.exists():
                        _require(_read(panel_path)==panel_info, 'G8 panel binding changed')
                    else:
                        atomic_json(panel_path, panel_info)
                    for name in selected:
                        if completed[name] is not None:
                            print(f'{name}: complete; skipping.', flush=True)
                            continue
                        cooling.check()
                        current = dict(config, variant=name, **{k:config['variants'][name][k]
                                       for k in ('min_epochs','max_epochs')})
                        context = None
                        if name == 'g8_statistics':
                            from .c_generator_g8_prior_training import prepare_and_train_prior
                            points, _ = _geometry(root, binding['geometry'])
                            prior, cache, certificate = prepare_and_train_prior(root, output, data,
                                torch.as_tensor(points, dtype=torch.float32), config, contract, signature,
                                cooling, lambda: stopped[0], torch.device('cuda'))
                            context = dict(prior=prior, mean=cache['feature_mean'], scale=cache['feature_scale'],
                                           certificate_sha256=certificate)
                            del cache
                        completed[name] = _train_one(root, output, name, data, panel, reference, ref_sha,
                            current, contract, signature, cooling, lambda: stopped[0], context=context)
                        context = None
                        if name == 'g8_statistics':
                            del prior
                        gc.collect()
                        torch.cuda.empty_cache()
                    cooling.finish()
                    _verify_bindings(root, contract)
                    summary = dict(signature=signature,
                        status='completed' if all(completed.values()) else 'selected_completed',
                        models=[r for r in completed.values() if r is not None],
                        pending_variants=[n for n,r in completed.items() if r is None],
                        cooling=cooling.snapshot(), finished_at_utc=_utc(),
                        extra_pilot_optimizer_updates=0, base_epoch=30,
                        inner_test_accessed=False, outer_validation_accessed=False, outer_test_accessed=False,
                        predictors_trained=False, bulk_generation_performed=False,
                        scientific_quality_selection_performed=False)
                    atomic_json(output/'summary.json', summary)
                    return summary
            finally:
                cooling.flush()
    finally:
        signal.signal(signal.SIGINT, previous)
