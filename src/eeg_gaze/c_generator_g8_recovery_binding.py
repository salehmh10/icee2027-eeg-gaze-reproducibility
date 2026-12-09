"""Read-only audit and explicit, additive continuation of the failed G8 run.

Original code, checkpoints and statistical-prior certificates are immutable.
Only ``initialize`` writes, and it must be called under the manual runner lock.
No function fits a model or reads EEG, and importing this module does no work.
"""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import shutil

import numpy as np

from . import c_generator_g8_training as parent
from . import c_generator_g8_prior_training as prior_training
from .c_generator_control import atomic_json
from .c_generator_training import _atomic_torch_save, _read, _require, _sha, _signature, _utc
from .c_generator_g6_training import _weight_digest

OUTPUT = 'artifacts/c_generator_g8_recovery_v1'
VARIANT = 'g8_statistics'
PRIOR_FILES = ('stage_manifest.json', 'cache_manifest.json', 'statistics_cache.npz',
               'prior_best.pt', 'certificate.json')


def _inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    _require(not Path(relative).is_absolute() and path.is_relative_to(root),
             f'Unsafe recovery path: {relative}')
    return path


def _finite(value, name='checkpoint'):
    """Check optimizer moments as well as current and best model weights."""
    import torch
    if isinstance(value, torch.Tensor):
        _require(bool(torch.isfinite(value).all()), f'Nonfinite tensor in {name}')
    elif isinstance(value, dict):
        for key, child in value.items():
            _finite(child, f'{name}.{key}')
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _finite(child, f'{name}[{index}]')
    elif isinstance(value, float):
        _require(math.isfinite(value), f'Nonfinite number in {name}')


def _current_config(config):
    return dict(config, variant=VARIANT,
                **{key: config['variants'][VARIANT][key] for key in ('min_epochs', 'max_epochs')})


def _check_checkpoint(saved, config, signature, reference_sha, count, certificate_sha):
    required = {'state', 'model', 'optimizer', 'scaler', 'noise_generator', 'auxiliary_generator', 'rng'}
    _require(set(saved) == required, 'Unexpected recovery checkpoint members')
    parent._check_resume(saved['state'], VARIANT, signature, reference_sha,
                         _current_config(config), count)
    _require(saved['state']['prior_certificate_sha256'] == certificate_sha,
             'Waveform checkpoint statistical prior differs')
    _finite(saved)


def _audit_prior(directory, original, original_signature):
    """Validate the original TRAIN-only prior without constructing its model."""
    import torch
    directory = Path(directory)
    stage = _read(directory / 'stage_manifest.json')
    identity, stage_signature = stage['identity'], stage['signature']
    config = original['config']
    settings = prior_training._settings(config)
    _require(_signature(identity) == stage_signature and identity['parent_signature'] == original_signature,
             'Prior stage identity differs')
    for key in ('code_sha256', 'data_binding_sha256', 'normalization_sha256', 'source_archive_sha256'):
        _require(identity[key] == original[key], f'Prior stage {key} differs')
    _require(identity['settings'] == settings, 'Prior fitting settings differ')
    scope = original['scientific_scope']
    rows = identity['rows']
    for role, count_key in (('train', 'train_count'), ('validation', 'validation_count')):
        expected = scope[count_key]
        _require(len(rows[role]) == expected and len(set(rows[role])) == expected,
                 f'Prior {role} row coverage differs')
    _require(not set(rows['train']).intersection(rows['validation']), 'Prior rows overlap')
    subjects = identity['subject_to_index']
    _require(sorted(subjects.values()) == list(range(len(subjects))), 'Prior identity map differs')
    _require(identity['feature_dim'] == 6 * config['architecture']['channels'] + 10,
             'Prior feature dimension differs')
    cache = _read(directory / 'cache_manifest.json')
    cache_sha = _sha(directory / 'cache_manifest.json')
    _require(cache['identity'] == identity and cache['signature'] == stage_signature
             and cache['sha256'] == _sha(directory / 'statistics_cache.npz')
             and cache['scaling_role'] == 'inner_train_only' and cache['scale_ddof'] == 0
             and cache['raw_eeg_retained'] is False and cache['test_accessed'] is False,
             'Prior statistics cache certificate differs')
    certificate = _read(directory / 'certificate.json')
    _require(certificate['signature'] == stage_signature
             and certificate['parent_signature'] == original_signature
             and certificate['cache_manifest_sha256'] == cache_sha
             and certificate['best_checkpoint_sha256'] == _sha(directory / 'prior_best.pt')
             and certificate['settings'] == settings and certificate['prior_config'] == settings['prior']
             and certificate['feature_spec'] == identity['feature_spec']
             and certificate['feature_version'] == identity['feature_version']
             and certificate['train_count'] == scope['train_count']
             and certificate['validation_count'] == scope['validation_count']
             and certificate['scaler_fit_role'] == 'inner_train_only'
             and certificate['prior_selection'] == 'best_inner_validation_nll'
             and certificate['frozen_for_waveform'] is True
             and certificate['test_accessed'] is False and certificate['raw_eeg_retained'] is False,
             'Frozen prior certificate differs')
    saved = torch.load(directory / 'prior_best.pt', map_location='cpu', weights_only=True)
    _require(saved['signature'] == stage_signature and saved['cache_manifest_sha256'] == cache_sha
             and saved['prior_config'] == settings['prior']
             and saved['feature_dim'] == identity['feature_dim'] and saved['num_subjects'] == len(subjects)
             and saved['epoch'] == certificate['best_epoch']
             and saved['validation_nll'] == certificate['best_validation_nll']
             and _weight_digest(saved['model']) == certificate['weights_sha256'],
             'Frozen prior checkpoint differs')
    _finite(saved, 'prior')
    # Load only the small metadata/scaling members; feature matrices are not read.
    with np.load(directory / 'statistics_cache.npz', allow_pickle=False) as stored:
        for role in ('train', 'validation'):
            _require(np.array_equal(stored[f'{role}_source_indices'], rows[role]),
                     f'Cached {role} source rows differ')
            ids = stored[f'{role}_subject_index']
            _require(ids.shape == (len(rows[role]),) and ids.dtype.kind in 'iu'
                     and np.all((ids >= 0) & (ids < len(subjects))), 'Cached prior subject IDs differ')
        mean, scale = stored['feature_mean'].copy(), stored['feature_scale'].copy()
    _require(mean.shape == scale.shape == (identity['feature_dim'],)
             and np.isfinite(mean).all() and np.isfinite(scale).all()
             and np.all(scale >= settings['feature_scale_floor']), 'Frozen prior scaling is invalid')
    return dict(identity=identity, certificate=certificate, saved=saved,
                certificate_sha256=_sha(directory / 'certificate.json'), mean=mean, scale=scale)


def prepare(root, extra_code_files):
    """Audit frozen parents and checkpoint on CPU; return a new signed contract.

    This function creates no directory and never accesses an EEG value.
    ``extra_code_files`` must include the complete additive recovery runner.
    """
    import torch
    root = Path(root).resolve()
    config, current = parent._prepare(root)
    source = root / parent.OUTPUT
    manifest = _read(source / 'manifest.json')
    original = manifest['contract']
    original_signature = manifest['signature']
    _require(_signature(original) == original_signature, 'Original G8 manifest changed')
    _require({k:v for k,v in original.items() if k != 'runtime'} == current,
             'Original G8 code/config/data contract differs')
    _require('runtime' in original, 'Original G8 runtime identity missing')
    parent._verify_bindings(root, original)
    for relative, digest in original['code_sha256'].items():
        _require(_sha(_inside(source / 'source_snapshot', relative)) == digest,
                 f'Original G8 source snapshot changed: {relative}')
    # _prepare already verifies this G6 certificate and its NPZ digest. Do not
    # load its large feature matrices merely to obtain the metadata identity.
    reference_sha = _read(root / parent.PARENT / 'feature_reference.json')['sha256']
    bound = dict(original['data_binding_sha256'])
    bound[parent.OUTPUT + '/manifest.json'] = _sha(source / 'manifest.json')
    for variant in ('g8_spectral', 'g8_memory'):
        completed = parent._completed(source / variant, original_signature, reference_sha)
        _require(completed is not None, f'Expected completed original {variant}')
        for relative in ('result.json', *completed['artifact_sha256']):
            path = _inside(source / variant, relative)
            bound[path.relative_to(root).as_posix()] = _sha(path)
    _require(not (source / VARIANT / 'result.json').exists(),
             'Original statistics generator is already complete; recovery is unnecessary')
    prior = _audit_prior(source / 'statistics_prior', original, original_signature)
    parent_checkpoint = parent.OUTPUT + '/' + VARIANT + '/latest.pt'
    checkpoint_sha = _sha(root / parent_checkpoint)
    saved = torch.load(root / parent_checkpoint, map_location='cpu', weights_only=True)
    _check_checkpoint(saved, config, original_signature, reference_sha,
                      original['scientific_scope']['train_count'], prior['certificate_sha256'])
    _require(saved['state']['phase'] == 'training', 'Recovery is restricted to a safe training batch boundary')
    _require(saved['state'].get('recovery_lineage') is None, 'Source is already a recovery checkpoint')
    cooling = _read(source / 'cooling.json')
    _require((cooling['work_seconds'], cooling['rest_seconds']) ==
             (config['work_seconds'], config['rest_seconds']), 'Original cooling policy differs')
    _finite(cooling, 'cooling')
    copied = {f'statistics_prior/{name}': _sha(source / 'statistics_prior' / name) for name in PRIOR_FILES}
    copied['cooling.json'] = _sha(source / 'cooling.json')
    for relative, digest in copied.items():
        bound[f'{parent.OUTPUT}/{relative}'] = digest
    bound[parent_checkpoint] = checkpoint_sha
    extras = tuple(dict.fromkeys(extra_code_files))
    _require(bool(extras), 'Recovery source files must be bound')
    code = dict(original['code_sha256'])
    for relative in extras:
        path = _inside(root, relative)
        _require(relative not in code, 'Recovery may only add source files')
        code[relative] = _sha(path)
    state = saved['state']
    lineage = dict(parent_signature=original_signature, parent_output=parent.OUTPUT,
        parent_checkpoint=parent_checkpoint, parent_checkpoint_sha256=checkpoint_sha,
        parent_checkpoint_state={key: state[key] for key in
            ('phase', 'current_epoch', 'cursor', 'train_samples', 'optimizer_updates')},
        reference_sha256=reference_sha, prior_certificate_sha256=prior['certificate_sha256'],
        copy_sha256=copied, policy='bounded_same_batch_precision_retry_v1',
        original_config_preserved=True, original_prior_reused_without_training=True,
        completed_siblings_retrained=False, original_artifacts_immutable=True)
    binding = copy.deepcopy(original)
    binding.update(code_sha256=code, data_binding_sha256=bound, recovery=lineage)
    return config, binding


def _copy_once(source, destination, digest):
    """An interrupted copy is retried, while a committed different file is refused."""
    _require(_sha(source) == digest, f'Recovery source changed: {source.name}')
    if destination.exists():
        _require(_sha(destination) == digest, f'Recovery copy changed: {destination.name}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f'.{os.getpid()}.tmp')
    try:
        shutil.copy2(source, temporary)
        _require(_sha(temporary) == digest, 'Recovery staged copy differs')
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def initialize(root, output, binding):
    """Add a versioned continuation under the caller's lock; never alter parents."""
    import torch
    root, output = Path(root).resolve(), Path(output).resolve()
    _require(output == root / OUTPUT and not output.is_symlink(), 'Unexpected recovery destination')
    _require('recovery' in binding, 'Recovery lineage missing')
    parent._verify_bindings(root, binding)
    signature = _signature(binding)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        manifest = _read(manifest_path)
        _require(manifest['signature'] == signature and manifest['contract'] == binding,
                 'Recovery binding changed; retain this version')
    else:
        _require(all(p.name == 'queue.lock' for p in output.iterdir()), 'Unbound recovery output exists')
        # Commit identity first so interruption during copies can resume safely.
        atomic_json(manifest_path, dict(signature=signature, contract=binding, created_at_utc=_utc()))
    for relative, digest in binding['code_sha256'].items():
        _copy_once(_inside(root, relative), _inside(output / 'source_snapshot', relative), digest)
    lineage = binding['recovery']
    source = _inside(root, lineage['parent_output'])
    for relative, digest in lineage['copy_sha256'].items():
        target = _inside(output, relative)
        if relative == 'cooling.json' and target.exists():
            original_cooling, current_cooling = _read(source / relative), _read(target)
            _require((current_cooling['work_seconds'], current_cooling['rest_seconds']) ==
                     (original_cooling['work_seconds'], original_cooling['rest_seconds'])
                     and current_cooling['total_work_seconds'] >= original_cooling['total_work_seconds']
                     and current_cooling['completed_rests'] >= original_cooling['completed_rests'],
                     'Recovery cooling budget regressed')
            _finite(current_cooling, 'cooling')
        else:
            _copy_once(source / relative, target, digest)
    latest = output / VARIANT / 'latest.pt'
    latest.parent.mkdir(exist_ok=True)
    original_latest = _inside(root, lineage['parent_checkpoint'])
    _require(_sha(original_latest) == lineage['parent_checkpoint_sha256'], 'Original latest checkpoint changed')
    checkpoint_lineage = {key:lineage[key] for key in
                          ('parent_signature', 'parent_checkpoint', 'parent_checkpoint_sha256', 'policy')}
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        _require(saved['state'].get('recovery_lineage') == checkpoint_lineage,
                 'Existing recovery checkpoint lineage differs')
        _require(saved['state']['optimizer_updates'] >= lineage['parent_checkpoint_state']['optimizer_updates'],
                 'Recovery checkpoint regressed')
    else:
        saved = torch.load(original_latest, map_location='cpu', weights_only=True)
        _check_checkpoint(saved, binding['config'], lineage['parent_signature'], lineage['reference_sha256'],
                          binding['scientific_scope']['train_count'], lineage['prior_certificate_sha256'])
        saved['state']['signature'] = signature
        saved['state']['recovery_lineage'] = checkpoint_lineage
        _atomic_torch_save(latest, saved)
    _check_checkpoint(saved, binding['config'], signature, lineage['reference_sha256'],
                      binding['scientific_scope']['train_count'], lineage['prior_certificate_sha256'])
    receipt = output / 'initialization.json'
    expected = dict(signature=signature, parent_checkpoint_sha256=lineage['parent_checkpoint_sha256'],
        parent_checkpoint_state=lineage['parent_checkpoint_state'], preserved_fields=
        ['model', 'optimizer', 'scaler', 'noise_generator', 'auxiliary_generator', 'rng',
         'state.history', 'state.best_weights', 'state.stopping', 'state.optimizer_updates'],
        original_artifacts_modified=False, prior_retrained=False)
    if receipt.exists():
        _require(_read(receipt) == expected, 'Recovery initialization record changed')
    else:
        atomic_json(receipt, expected)
    return signature


def load_prior_context(root, output, binding, device):
    """Load the copied, certified frozen prior and TRAIN scaling; no fitting."""
    from .c_generator_g8_statistics import build_statistics_prior
    root, output = Path(root).resolve(), Path(output).resolve()
    _require(output == root / OUTPUT, 'Unexpected recovery prior destination')
    lineage = binding['recovery']
    original_manifest = _read(_inside(root, lineage['parent_output']) / 'manifest.json')
    _require(original_manifest['signature'] == lineage['parent_signature']
             and _signature(original_manifest['contract']) == lineage['parent_signature'],
             'Original prior parent identity changed')
    for relative, digest in lineage['copy_sha256'].items():
        if relative.startswith('statistics_prior/'):
            _require(_sha(_inside(output, relative)) == digest, f'Copied frozen prior changed: {relative}')
    audit = _audit_prior(output / 'statistics_prior', original_manifest['contract'], lineage['parent_signature'])
    _require(audit['certificate_sha256'] == lineage['prior_certificate_sha256'], 'Recovery prior changed')
    saved = audit['saved']
    prior = build_statistics_prior(saved['num_subjects'], saved['feature_dim'], saved['prior_config']).to(device)
    prior.load_state_dict(saved['model'], strict=True)
    prior.eval().requires_grad_(False)
    _require(_weight_digest(prior.state_dict()) == audit['certificate']['weights_sha256'],
             'Loaded frozen prior weights differ')
    return dict(prior=prior, mean=audit['mean'], scale=audit['scale'],
                certificate_sha256=audit['certificate_sha256'])
