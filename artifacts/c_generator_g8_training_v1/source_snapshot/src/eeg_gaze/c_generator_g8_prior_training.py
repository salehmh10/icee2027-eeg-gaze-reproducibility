"""Explicit G8 statistical-prior stage; import performs no data or model work.

Only the caller's frozen inner TRAIN/VALIDATION views are accessed. EEG is
reduced to fixed features in bounded batches and is never retained in a cache.
Training uses FP32 NLL, a fresh optimizer, and a separately checkpointed shuffle
generator. The caller owns the queue lock, manual launch and cooling budget.
"""
from __future__ import annotations

import math
from pathlib import Path
import random

import numpy as np

from .c_generator_control import EarlyStopping, atomic_json
from .c_generator_g6_training import _atomic_npz, _capture_rng, _restore_rng, _weight_digest
from .c_generator_training import (_atomic_torch_save, _cpu_weights, _read,
                                  _require, _sha, _signature, _utc)


DEFAULT_STATISTICS = {
    'cache_batch_size': 32, 'feature_scale_floor': .05,
    'prior': {'layers': 4, 'hidden': 128, 'condition_width': 64, 'log_scale_bound': 1.5},
    'training': {'seed': 20261118, 'shuffle_seed': 20261119, 'batch_size': 64,
                 'validation_batch_size': 128, 'learning_rate': .0002,
                 'weight_decay': .0001, 'gradient_clip_norm': 1.,
                 'max_epochs': 40, 'min_epochs': 20, 'patience': 8,
                 'min_delta': 0., 'checkpoint_active_seconds': 300},
}
ROLES = ('train', 'validation')


def _statistics_api():
    from . import c_generator_g8_statistics
    return c_generator_g8_statistics


def _settings(config):
    supplied = config['statistics']
    result = {k: supplied.get(k, DEFAULT_STATISTICS[k])
              for k in ('cache_batch_size', 'feature_scale_floor')}
    for section in ('prior', 'training'):
        result[section] = {**DEFAULT_STATISTICS[section], **supplied.get(section, {})}
    t = result['training']
    for name in ('seed', 'shuffle_seed', 'batch_size', 'validation_batch_size',
                 'max_epochs', 'min_epochs', 'patience'):
        _require(type(t[name]) is int and t[name] >= (0 if 'seed' in name else 1),
                 f'Invalid prior setting {name}')
    _require(type(result['cache_batch_size']) is int and result['cache_batch_size'] > 0,
             'Invalid statistics cache batch size')
    for name in ('learning_rate', 'gradient_clip_norm', 'checkpoint_active_seconds'):
        _require(math.isfinite(t[name]) and t[name] > 0, f'Invalid prior setting {name}')
    _require(math.isfinite(t['weight_decay']) and t['weight_decay'] >= 0,
             'Invalid prior weight decay')
    _require(math.isfinite(result['feature_scale_floor']) and result['feature_scale_floor'] > 0,
             'Invalid statistics feature scale floor')
    EarlyStopping(**{k: t[k] for k in ('max_epochs', 'min_epochs', 'patience', 'min_delta')})
    return result


def _verify_sources(root, data, binding):
    """Verify metadata/code bindings; archive bytes were verified by data opening."""
    for key in ('code_sha256', 'data_binding_sha256'):
        for relative, digest in binding[key].items():
            path = (root / relative).resolve()
            _require(path.is_relative_to(root) and _sha(path) == digest,
                     f'G8 prior source binding changed: {relative}')
    _require(data.spec.archive_sha256 == binding['source_archive_sha256'],
             'G8 prior archive identity differs')
    norm_path = root / 'artifacts/c_generator_normalization_v1/normalization.json'
    _require(_sha(norm_path) == binding['normalization_sha256'], 'G8 normalization changed')
    _require(data.normalization['subject_to_index'] == data.spec.subject_to_index,
             'G8 statistical prior identity mapping differs')
    _require(np.array_equal(data.train.source_indices, data.spec.train_indices),
             'Statistics fitting requires exact frozen TRAIN rows')
    _require(not np.intersect1d(data.train.source_indices, data.validation.source_indices).size,
             'Statistics TRAIN and VALIDATION overlap')
    if hasattr(data, '_check_open'):
        data._check_open()


def _read_arrays(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def _validate_chunk(arrays, view, start, stop, stage_signature, feature_dim):
    expected = {'features', 'xy', 'subject_index', 'source_indices', 'signature'}
    _require(set(arrays) == expected and arrays['signature'].item() == stage_signature,
             'Statistics chunk identity differs')
    n = stop - start
    _require(arrays['features'].shape == (n, feature_dim) and arrays['xy'].shape == (n, 2),
             'Statistics chunk dimensions differ')
    _require(arrays['subject_index'].dtype.kind in 'iu'
             and arrays['source_indices'].dtype.kind in 'iu'
             and np.array_equal(arrays['subject_index'], view.subject_indices[start:stop])
             and np.array_equal(arrays['source_indices'], view.source_indices[start:stop]),
             'Statistics chunk provenance differs')
    _require(np.isfinite(arrays['features']).all() and np.isfinite(arrays['xy']).all(),
             'Nonfinite statistics cache')


def _cache_role(directory, role, view, geometry, settings, stage_signature,
                feature_dim, cooling, cancelled):
    import torch
    directory.mkdir(exist_ok=True)
    journal = directory / f'{role}_progress.json'
    if journal.exists():
        state = _read(journal)
        _require(state['signature'] == stage_signature and state['role'] == role
                 and state['count'] == len(view), 'Statistics cache resume differs')
    else:
        state = dict(signature=stage_signature, role=role, phase='cache',
                     cursor=0, count=len(view), chunks=[])
        atomic_json(journal, state)
    chunks, cursor = [], 0
    for record in state['chunks']:
        path = directory / record['file']
        _require(path.resolve().is_relative_to(directory.resolve())
                 and record['start'] == cursor and cursor < record['stop'] <= len(view)
                 and _sha(path) == record['sha256'], 'Statistics chunk journal is invalid')
        arrays = _read_arrays(path)
        _validate_chunk(arrays, view, cursor, record['stop'], stage_signature, feature_dim)
        chunks.append(arrays)
        cursor = record['stop']
    _require(cursor == state['cursor'], 'Statistics cache cursor disagrees with journal')
    while cursor < len(view):
        if cancelled():
            cooling.flush()
            raise KeyboardInterrupt
        cooling.check()
        stop = min(cursor + settings['cache_batch_size'], len(view))
        path = directory / f'{role}_{cursor:08d}_{stop:08d}.npz'
        # No committed chunk is overwritten. A crash between payload/commit is
        # rejected explicitly rather than trusting an unbound partial cache.
        _require(not path.exists(), 'Uncommitted statistics chunk exists; inspect before resuming')
        batch = view.get_batch(range(cursor, stop))
        with torch.inference_mode():
            features = _statistics_api().statistical_features(
                torch.from_numpy(batch['eeg']), geometry).float().cpu().numpy()
        arrays = dict(features=features, xy=np.array(batch['xy'], dtype=np.float32),
                      subject_index=np.array(batch['subject_index'], dtype=np.int64),
                      source_indices=np.array(batch['source_index'], dtype=np.int64),
                      signature=np.asarray(stage_signature))
        _validate_chunk(arrays, view, cursor, stop, stage_signature, feature_dim)
        _atomic_npz(path, arrays)
        state['chunks'].append(dict(file=path.name, start=cursor, stop=stop, sha256=_sha(path)))
        state['cursor'] = stop
        state['phase'] = 'complete' if stop == len(view) else 'cache'
        atomic_json(journal, state)
        chunks.append(arrays)
        cursor = stop
        del batch, features
        cooling.flush()
    return {key: np.concatenate([part[key] for part in chunks], axis=0)
            for key in ('features', 'xy', 'subject_index', 'source_indices')}


def _prepare_cache(directory, data, geometry, settings, identity, cooling, cancelled):
    stage_signature = _signature(identity)
    manifest = directory / 'cache_manifest.json'
    path = directory / 'statistics_cache.npz'
    if manifest.exists():
        certificate = _read(manifest)
        _require(certificate['identity'] == identity
                 and certificate['signature'] == stage_signature
                 and _sha(path) == certificate['sha256'], 'Statistics cache certificate differs')
        arrays = _read_arrays(path)
    else:
        _require(not path.exists(), 'Statistics cache without certificate; inspect before continuing')
        chunks_dir = directory / 'cache_chunks'
        arrays = {}
        for role in ROLES:
            role_arrays = _cache_role(chunks_dir, role, getattr(data, role), geometry, settings,
                                      stage_signature, identity['feature_dim'], cooling, cancelled)
            arrays.update({f'{role}_{key}': value for key, value in role_arrays.items()})
        # Only TRAIN contributes to the population mean/std. VALIDATION remains
        # a held-out NLL monitor and never affects these transformations.
        reference = arrays['train_features'].astype(np.float64)
        arrays['feature_mean'] = reference.mean(axis=0).astype(np.float32)
        arrays['feature_scale'] = np.maximum(reference.std(axis=0, ddof=0),
                                            settings['feature_scale_floor']).astype(np.float32)
        _atomic_npz(path, arrays)
        atomic_json(manifest, dict(signature=stage_signature, identity=identity, sha256=_sha(path),
            scaling_role='inner_train_only', scale_ddof=0, raw_eeg_retained=False,
            test_accessed=False, created_at_utc=_utc()))
    expected = {f'{role}_{key}' for role in ROLES
                for key in ('features', 'xy', 'subject_index', 'source_indices')}
    expected.update(('feature_mean', 'feature_scale'))
    _require(set(arrays) == expected, 'Unexpected statistics cache members')
    for role in ROLES:
        view = getattr(data, role)
        part = {key: arrays[f'{role}_{key}'] for key in
                ('features', 'xy', 'subject_index', 'source_indices')}
        part['signature'] = np.asarray(stage_signature)
        _validate_chunk(part, view, 0, len(view), stage_signature, identity['feature_dim'])
    _require(arrays['feature_mean'].shape == arrays['feature_scale'].shape == (identity['feature_dim'],)
             and np.isfinite(arrays['feature_mean']).all() and np.isfinite(arrays['feature_scale']).all()
             and np.all(arrays['feature_scale'] >= settings['feature_scale_floor']),
             'Invalid TRAIN statistics scaling')
    return arrays, _sha(manifest)


def _check_state(state, signature, n, v, settings):
    t = settings['training']
    epoch, cursor = state['epoch'], state['cursor']
    _require(state['signature'] == signature and state['phase'] in ('training', 'validation', 'finished'),
             'Prior resume identity/phase differs')
    _require(type(epoch) is int and 1 <= epoch <= t['max_epochs']
             and type(cursor) is int and 0 <= cursor <= n
             and (cursor % t['batch_size'] == 0 or cursor == n), 'Invalid prior training cursor')
    val_cursor = state['validation_cursor']
    _require(type(val_cursor) is int and 0 <= val_cursor <= v
             and (val_cursor % t['validation_batch_size'] == 0 or val_cursor == v),
             'Invalid prior validation cursor')
    _require(state['optimizer_updates'] == (epoch - 1) * math.ceil(n / t['batch_size'])
             + math.ceil(cursor / t['batch_size']), 'Prior optimizer counter differs')
    completed = epoch if state['phase'] == 'finished' else epoch - 1
    _require([row['epoch'] for row in state['history']] == list(range(1, completed + 1)),
             'Prior history/cursor disagree')
    if state['phase'] in ('validation', 'finished'):
        _require(cursor == n, 'Prior epoch coverage incomplete')
    if state['phase'] == 'training':
        _require(val_cursor == 0, 'Prior training phase has partial validation')
    if state['phase'] == 'finished':
        _require(val_cursor == v and state['stop_reason'] in ('patience', 'max_epochs'),
                 'Prior completion is incomplete')
    order = state['order'].cpu().numpy()
    _require(np.array_equal(np.sort(order), np.arange(n)), 'Invalid checkpointed prior epoch order')


def _cache_batch(cache, role, rows, device):
    import torch
    rows = np.asarray(rows, dtype=np.int64)
    features = ((cache[f'{role}_features'][rows] - cache['feature_mean']) / cache['feature_scale'])
    return tuple(torch.from_numpy(np.ascontiguousarray(value)).to(device)
                 for value in (features, cache[f'{role}_xy'][rows], cache[f'{role}_subject_index'][rows]))


def _train_prior(directory, cache, settings, num_subjects, signature, cache_sha,
                 cooling, cancelled, device):
    import torch
    t = settings['training']
    device = torch.device(device)
    random.seed(t['seed']); np.random.seed(t['seed']); torch.manual_seed(t['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(t['seed'])
    prior = _statistics_api().build_statistics_prior(num_subjects, len(cache['feature_mean']),
                                                     settings['prior']).to(device)
    optimizer = torch.optim.AdamW(prior.parameters(), lr=t['learning_rate'], weight_decay=t['weight_decay'])
    generator = torch.Generator(device='cpu').manual_seed(t['shuffle_seed'])
    n, v = len(cache['train_features']), len(cache['validation_features'])
    stopping = EarlyStopping(**{k: t[k] for k in ('max_epochs', 'min_epochs', 'patience', 'min_delta')})
    state = dict(signature=signature, cache_manifest_sha256=cache_sha, epoch=1, cursor=0,
                 validation_cursor=0, phase='training', optimizer_updates=0, train_sum=0., validation_sum=0.,
                 history=[], stopping=stopping.state_dict(), best_weights=None, stop_reason=None,
                 order=torch.randperm(n, generator=generator))
    latest = directory / 'prior_latest.pt'
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        state = saved['state']
        _check_state(state, signature, n, v, settings)
        _require(state['cache_manifest_sha256'] == cache_sha, 'Prior resume statistics cache changed')
        prior.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        generator.set_state(saved['generator'].cpu())
        _restore_rng(saved['rng'])
        stopping = EarlyStopping.from_state_dict(state['stopping'])
        del saved
    safe, last_work = True, cooling.snapshot()['total_work_seconds']

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def save():
        nonlocal last_work
        sync()
        state['stopping'] = stopping.state_dict()
        _check_state(state, signature, n, v, settings)
        _atomic_torch_save(latest, dict(state=state, model=prior.state_dict(),
            optimizer=optimizer.state_dict(), generator=generator.get_state(), rng=_capture_rng(), precision='float32'))
        atomic_json(directory / 'prior_history.json', state['history'])
        atomic_json(directory / 'prior_progress.json', dict(signature=signature, phase=state['phase'],
            epoch=state['epoch'], next_training_row=state['cursor'], next_validation_row=state['validation_cursor'],
            optimizer_updates=state['optimizer_updates'], updated_at_utc=_utc()))
        cooling.flush()
        last_work = cooling.snapshot()['total_work_seconds']

    def boundary():
        sync()
        if cancelled():
            save()
            raise KeyboardInterrupt
        cooling.check(before_rest=save)
        if cooling.snapshot()['total_work_seconds'] - last_work >= t['checkpoint_active_seconds']:
            save()

    try:
        if not latest.exists():
            save()
        while state['phase'] != 'finished':
            if state['phase'] == 'training':
                prior.train()
                while state['cursor'] < n:
                    boundary()
                    end = min(state['cursor'] + t['batch_size'], n)
                    rows = state['order'][state['cursor']:end].numpy()
                    features, gaze, ids = _cache_batch(cache, 'train', rows, device)
                    safe = False
                    optimizer.zero_grad(set_to_none=True)
                    loss = -prior.log_prob(features, gaze, ids).mean()
                    value = float(loss.detach().item())
                    _require(math.isfinite(value), 'Nonfinite statistical prior NLL')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(prior.parameters(), t['gradient_clip_norm'], error_if_nonfinite=True)
                    optimizer.step()
                    sync()
                    state['train_sum'] += value * (end - state['cursor'])
                    state['cursor'] = end
                    state['optimizer_updates'] += 1
                    safe = True
                    del loss, features, gaze, ids
                    boundary()
                state['phase'] = 'validation'
                save()
            if state['phase'] == 'validation':
                prior.eval()
                while state['validation_cursor'] < v:
                    boundary()
                    start = state['validation_cursor']
                    end = min(start + t['validation_batch_size'], v)
                    with torch.inference_mode():
                        value = float((-prior.log_prob(*_cache_batch(cache, 'validation', np.arange(start, end), device)).mean()).item())
                    _require(math.isfinite(value), 'Nonfinite statistical prior validation NLL')
                    state['validation_sum'] += value * (end - start)
                    state['validation_cursor'] = end
                    boundary()
                val = state['validation_sum'] / v
                decision = stopping.observe(state['epoch'], val)
                if decision['improved']:
                    state['best_weights'] = _cpu_weights(prior)
                state['history'].append(dict(epoch=state['epoch'], training_nll=state['train_sum'] / n,
                    validation_nll=val, optimizer_updates=state['optimizer_updates'], **decision))
                print(f'G8 prior epoch {state["epoch"]}: validation NLL={val:.6f}; best={stopping.best_epoch}', flush=True)
                state['stop_reason'] = decision['reason']
                if decision['should_stop']:
                    state['phase'] = 'finished'
                else:
                    state.update(epoch=state['epoch'] + 1, phase='training', cursor=0, validation_cursor=0,
                                 train_sum=0., validation_sum=0., order=torch.randperm(n, generator=generator))
                save()
        _require(state['best_weights'] is not None, 'Prior never completed a valid validation epoch')
        prior.load_state_dict(state['best_weights'], strict=True)
        prior.eval().requires_grad_(False)
        best = directory / 'prior_best.pt'
        _atomic_torch_save(best, dict(signature=signature, cache_manifest_sha256=cache_sha,
            epoch=stopping.best_epoch, validation_nll=stopping.best_loss, model=_cpu_weights(prior),
            prior_config=settings['prior'], feature_dim=len(cache['feature_mean']), num_subjects=num_subjects))
        return prior, dict(completed_epochs=stopping.epoch, best_epoch=stopping.best_epoch,
                           best_validation_nll=stopping.best_loss, stop_reason=state['stop_reason'],
                           optimizer_updates=state['optimizer_updates'], weights_sha256=_weight_digest(prior.state_dict()),
                           best_checkpoint_sha256=_sha(best), latest_checkpoint_sha256=_sha(latest))
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt) and safe:
            save()
        atomic_json(directory / 'prior_failure.json', dict(signature=signature,
            error=f'{type(error).__name__}: {error}', resume_from='prior_latest.pt',
            automatic_retry=False, updated_at_utc=_utc()))
        raise


def prepare_and_train_prior(root, output, data, geometry, config, binding, signature,
                            cooling, cancelled, device):
    """Run only after explicit caller launch; return frozen prior, NumPy cache, certificate SHA."""
    import torch
    root, output = Path(root).resolve(), Path(output).resolve()
    _require(output.is_relative_to(root), 'Statistical prior output must be inside the project')
    settings = _settings(config)
    _verify_sources(root, data, binding)
    directory = output / 'statistics_prior'
    _require(not directory.is_symlink(), 'Unsafe statistics prior output')
    directory.mkdir(parents=True, exist_ok=True)
    channels = len(data.normalization['eeg_mean'])
    api = _statistics_api()
    geometry = torch.as_tensor(geometry, dtype=torch.float32, device='cpu') if geometry is not None else None
    identity = dict(schema_version=1, parent_signature=signature, settings=settings,
        feature_version=api.STATISTICS_VERSION, feature_dim=6 * channels + 10,
        feature_spec=api.statistics_feature_spec(channels=channels, sample_rate=500, geometry=geometry is not None),
        feature_input='frozen_global_channel_TRAIN_normalized_EEG',
        geometry_sha256=None if geometry is None else _weight_digest({'geometry': geometry}),
        source_archive_sha256=binding['source_archive_sha256'], normalization_sha256=binding['normalization_sha256'],
        subject_to_index=data.spec.subject_to_index, data_binding_sha256=binding['data_binding_sha256'],
        code_sha256=binding['code_sha256'],
        rows={role: getattr(data, role).source_indices.tolist() for role in ROLES})
    stage_signature = _signature(identity)
    stage_manifest = directory / 'stage_manifest.json'
    if stage_manifest.exists():
        _require(_read(stage_manifest) == dict(signature=stage_signature, identity=identity),
                 'Statistical prior stage identity changed')
    else:
        _require(not any(directory.iterdir()), 'Unbound statistical prior output exists')
        atomic_json(stage_manifest, dict(signature=stage_signature, identity=identity))
    cache, cache_sha = _prepare_cache(directory, data, geometry, settings, identity, cooling, cancelled)
    certificate_path = directory / 'certificate.json'
    if certificate_path.exists():
        certificate = _read(certificate_path)
        _require(certificate['signature'] == stage_signature and certificate['cache_manifest_sha256'] == cache_sha,
                 'Completed prior identity differs')
        best = directory / 'prior_best.pt'
        _require(_sha(best) == certificate['best_checkpoint_sha256'], 'Completed statistical prior changed')
        saved = torch.load(best, map_location='cpu', weights_only=True)
        _require(saved['signature'] == stage_signature and saved['cache_manifest_sha256'] == cache_sha,
                 'Statistical prior checkpoint binding differs')
        prior = api.build_statistics_prior(len(data.spec.subject_to_index), identity['feature_dim'], settings['prior']).to(device)
        prior.load_state_dict(saved['model'], strict=True)
        prior.eval().requires_grad_(False)
        _require(_weight_digest(prior.state_dict()) == certificate['weights_sha256'], 'Prior weight digest differs')
    else:
        prior, completion = _train_prior(directory, cache, settings, len(data.spec.subject_to_index),
            stage_signature, cache_sha, cooling, cancelled, device)
        _verify_sources(root, data, binding)
        atomic_json(certificate_path, dict(signature=stage_signature, parent_signature=signature,
            cache_manifest_sha256=cache_sha, feature_spec=identity['feature_spec'], feature_version=api.STATISTICS_VERSION,
            prior_config=settings['prior'], settings=settings, train_count=len(data.train), validation_count=len(data.validation),
            scaler_fit_role='inner_train_only', prior_selection='best_inner_validation_nll',
            raw_eeg_retained=False, test_accessed=False, frozen_for_waveform=True,
            completed_at_utc=_utc(), **completion))
    _verify_sources(root, data, binding)
    return prior, cache, _sha(certificate_path)
