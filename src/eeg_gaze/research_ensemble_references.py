"""Frozen Part A reference adapters for the explicitly invoked closure workflow.

Importing this module uses only the standard library and performs no I/O.
Discovery verifies metadata, source snapshots and opaque checkpoint digests; it
does not deserialize weights or open EEG/features. Prediction is called only by
the manual closure workflow, with an already authorized validation/test dataset.
Old development-only loaders and their sealed-test contracts remain unchanged.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import pickle
import platform
import sys
import weakref


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'artifacts/part_a_development'
SPLIT = ROOT / 'artifacts/a0_20261022'
FEATURE_ARCHIVE = ROOT.parent / 'EEGEYENET DATA/Position_task_with_dots_synchronised_min_hilbert.npz'
RAW_SHA256 = 'd7cba573c392b1824003faca73bfb4ef09b460f3e5bc44e2ca75c9d9e2526dbd'
FEATURE_SHA256 = '299dab9884cf94fa627a76ab1c001276676722f3312ad217c72fa1b7fd3d6492'
SPLIT_SHA256 = '4a0952999a0ea0b699b7f8b2af352f6125e45016aee5df432e170682110b5510'
SEEDS = (11, 22, 33, 44, 55)
NEURAL_MODELS = ('cnn', 'pyramidal_cnn', 'eegnet', 'inception_time', 'xception')
CLASSICAL_MODELS = ('knn', 'rbf_svr', 'linear_regression', 'ridge', 'lasso',
                    'elastic_net', 'random_forest', 'gradient_boost', 'adaboost', 'xgboost')
_BINDING_KEYS = ('model', 'seed', 'mode', 'batch_size', 'precision', 'train_count',
                 'validation_count', 'validation_sha256', 'archive_sha256',
                 'code_and_protocol_sha256', 'max_epochs', 'train_shuffle',
                 'early_stopping_patience', 'environment')
_HASH_CACHE = {}
_FEATURE_CACHE = weakref.WeakKeyDictionary()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _stat(path):
    value = path.stat()
    return (os.getpid(), str(path.resolve()), value.st_dev, value.st_ino,
            value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _digest(path):
    path = Path(path)
    before = _stat(path)
    _require(path.is_file() and before[4] > 0, f'Missing or empty artifact: {path}')
    result = _HASH_CACHE.get(before)
    if result is None:
        hasher = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                hasher.update(block)
        _require(_stat(path) == before, f'Artifact changed while hashing: {path}')
        result = hasher.hexdigest()
        _HASH_CACHE[before] = result
    return result


def _path(relative):
    _require(isinstance(relative, str) and relative, 'Expected a relative artifact path')
    relative = relative.replace('\\', '/')
    candidate = Path(relative)
    _require(not candidate.is_absolute() and '..' not in candidate.parts,
             'Artifact path must remain within the project')
    path = (ROOT / candidate).resolve()
    _require(path.is_relative_to(ROOT.resolve()), 'Artifact path escapes the project')
    return path


def _relative(path):
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _read(path):
    def reject_constant(value):
        raise ValueError(f'Nonfinite JSON constant: {value}')
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), parse_constant=reject_constant)


def _verify_digest(path, expected):
    _require(isinstance(expected, str) and len(expected) == 64
             and all(char in '0123456789abcdef' for char in expected), 'Invalid SHA256 binding')
    _require(_digest(path) == expected, f'Artifact SHA256 mismatch: {path}')


def _sealed(record):
    _require(record.get('test_arrays_accessed') is False and record.get('test_evaluated') is False,
             'Reference artifact was not frozen with sealed-test flags')


def _verify_sources(directory, sources):
    _require(isinstance(sources, dict) and sources, 'Missing source/config provenance')
    normalized = {}
    for name, expected in sources.items():
        path = _path(name)
        relative = _relative(path)
        _require(relative not in normalized, 'Duplicate source path after normalization')
        normalized[relative] = expected
        _verify_digest(path, expected)
        snapshot = (directory / 'source_snapshot' / relative).resolve()
        _require(snapshot.is_relative_to((directory / 'source_snapshot').resolve()),
                 'Source snapshot path escapes its directory')
        _verify_digest(snapshot, expected)
    return normalized


def _check_metrics(metrics):
    _require(isinstance(metrics, dict) and metrics.get('sample_count') == 3009,
             'Reference metrics do not cover the frozen validation set')
    for key in ('mse_px2', 'coordinate_rmse_px', 'mean_euclidean_px'):
        value = metrics.get(key)
        _require(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0,
                 f'Invalid reference metric: {key}')


def _neural_mode(model, seed):
    if model == 'cnn':
        return 'extended_epochs' if seed == 11 else 'cnn_500_10'
    return 'cnn_baseline_500_10'


def _member_from_run(run_path, kind):
    record = _read(run_path)
    model, seed = record.get('model'), record.get('seed')
    models = NEURAL_MODELS if kind == 'part_a_neural' else CLASSICAL_MODELS
    _require(kind in ('part_a_neural', 'part_a_classical') and model in models
             and type(seed) is int and seed in SEEDS, 'Unregistered reference model/seed')
    branch = 'runs' if kind == 'part_a_neural' else 'classical'
    _require(run_path.name == 'run.json' and run_path.parent.parent.resolve()
             == (BASE / branch / model / f'seed_{seed}').resolve(), 'Unexpected reference run path')
    _require(record.get('status') == 'completed' and record.get('train_count') == 13793
             and record.get('validation_count') == 3009, 'Reference is not a completed full-data run')
    _sealed(record)
    _verify_digest(SPLIT / 'validation.json', SPLIT_SHA256)
    if kind == 'part_a_neural':
        expected = dict(mode=_neural_mode(model, seed), max_epochs=500,
                        early_stopping_patience=10, checkpoint_for_report='last',
                        batch_size=64, precision='float32', checkpoint_version=2,
                        train_shuffle=True, archive_sha256=RAW_SHA256,
                        validation_sha256=SPLIT_SHA256)
        _require(all(record.get(key) == value for key, value in expected.items()),
                 'CNN reference must use the completed 500/10 LAST-checkpoint protocol')
        sources = _verify_sources(run_path.parent, record['code_and_protocol_sha256'])
        _require({'src/eeg_gaze/paper_cnns.py', 'src/eeg_gaze/development_data.py',
                  'src/eeg_gaze/training_state.py', 'configs/part_a_protocol.json',
                  'configs/part_a_cnn_models.json'} <= sources.keys(), 'CNN provenance incomplete')
        history, epoch = record.get('history'), record.get('last_complete_epoch')
        _require(type(epoch) is int and 1 <= epoch <= 500 and isinstance(history, list)
                 and len(history) == epoch and [row.get('epoch') for row in history]
                 == list(range(1, epoch + 1)), 'CNN complete history is inconsistent')
        _require(all(row.get('training_samples_seen') == 13793
                     and row.get('validation_samples_seen') == 3009 for row in history),
                 'CNN history contains partial-data epochs')
        best, stale = float('inf'), 0
        for row in history:
            value = row['validation_metrics']['mse_px2']
            _require(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0,
                     'CNN history contains a nonfinite validation loss')
            if value < best:
                best, stale = value, 0
            else:
                stale += 1
        _require(record.get('best_validation_mse') == best and record.get('stale_epochs') == stale
                 and (epoch == 500 or stale == 10), 'CNN record has not reached its bound stopping rule')
        metrics = history[-1]['validation_metrics']
        binding = {key: record[key] for key in _BINDING_KEYS}
        if record['mode'] == 'extended_epochs':
            binding['continuation'] = record['continuation']
        checkpoint = run_path.with_name('last.pt')
        extra = dict(checkpoint_policy='last', epoch=epoch, binding=binding,
                     environment=record['environment'], target_dtype='float32')
    else:
        _require(record.get('feature_count') == 258 and record.get('scaling') == 'none'
                 and record.get('pca') is False and record.get('two_independent_xy_estimators') is True
                 and record.get('completed_coordinates') == ['x', 'y']
                 and record.get('protocol') == 'paper_first_classical_published_hilbert',
                 'Classical published-feature contract changed')
        sources = _verify_sources(run_path.parent, record['code_and_config_sha256'])
        required = {'src/eeg_gaze/classical_development.py', 'src/eeg_gaze/development_data.py',
                    'configs/part_a_classical_models.json',
                    'artifacts/part_a_development/hilbert_audit.json',
                    'artifacts/a0_20261022/validation.json'}
        _require(required <= sources.keys(), 'Classical provenance incomplete')
        binding = record['bindings']
        expected = dict(archive_sha256=FEATURE_SHA256, raw_archive_sha256=RAW_SHA256,
                        audit_sha256=sources['artifacts/part_a_development/hilbert_audit.json'],
                        config_sha256=sources['configs/part_a_classical_models.json'],
                        split_validation_sha256=SPLIT_SHA256)
        _require(binding == expected, 'Classical model/data binding differs')
        metrics = record['validation_metrics']
        checkpoint = run_path.with_name('estimators.pkl')
        prediction_path = run_path.with_name('validation_predictions.npz')
        _verify_digest(prediction_path, record['validation_predictions_sha256'])
        extra = dict(checkpoint_policy='completed_fit', binding=binding,
                     environment=record['environment'], effective_parameters=record['effective_parameters'],
                     cpu_thread_limit=record['cpu_thread_limit'], target_dtype='float64',
                     validation_predictions_path=_relative(prediction_path),
                     validation_predictions_sha256=record['validation_predictions_sha256'])
    _check_metrics(metrics)
    _verify_digest(checkpoint, record['checkpoint_sha256'])
    return dict(member_id=f'A_{model}_{seed}', kind=kind, experiment=model, seed=seed,
                family=None, run_json_path=_relative(run_path),
                checkpoint_path=_relative(checkpoint), checkpoint_sha256=record['checkpoint_sha256'],
                run_json_sha256=_digest(run_path), expected_validation_metrics=metrics,
                source_sha256=sources, **extra)


def discover_reference_members():
    """Return exactly 25 CNN LAST weights and 50 fitted classical XY bundles.

    Hashing verifies opaque artifact bytes, never deserializes a checkpoint, and
    never opens raw/feature arrays. Duplicate eligible completed runs fail closed.
    """
    members = []
    for kind, branch, models in (('part_a_neural', 'runs', NEURAL_MODELS),
                                 ('part_a_classical', 'classical', CLASSICAL_MODELS)):
        for model in models:
            for seed in SEEDS:
                eligible = []
                for path in sorted((BASE / branch / model / f'seed_{seed}').glob('*/run.json')):
                    record = _read(path)
                    if record.get('status') != 'completed':
                        continue
                    if kind == 'part_a_neural' and (
                            record.get('mode') != _neural_mode(model, seed)
                            or record.get('max_epochs') != 500
                            or record.get('early_stopping_patience') != 10):
                        continue
                    eligible.append(path)
                _require(len(eligible) == 1, f'Expected exactly one completed reference: {model}/{seed}')
                members.append(_member_from_run(eligible[0], kind))
    _require(len(members) == 75 and len({row['member_id'] for row in members}) == 75,
             'Part A reference roster is incomplete or duplicated')
    return members


def discover_mean_baseline():
    """Bind the previously fitted deterministic training mean; no refitting."""
    path = BASE / 'naive_guessing/validation_metrics.json'
    record = _read(path)
    _sealed(record)
    mean = [406.3270427028202, 298.9446313347348]
    _require(record.get('status') == 'completed_validation_only'
             and record.get('mean_train_xy_px') == mean
             and record.get('sample_counts') == {'train': 13793, 'validation': 3009}
             and record.get('source_archive_sha256') == RAW_SHA256
             and record.get('split_validation_sha256') == SPLIT_SHA256
             and record.get('accumulation_dtype') == record.get('target_dtype') == 'float64'
             and record.get('deterministic') is True, 'Frozen naive baseline differs')
    _require(set(record.get('split_artifact_sha256', {}))
             == {'validation.json', 'split_manifest.json', 'split_indices.npz'}, 'Baseline split proof incomplete')
    for name, expected in record['split_artifact_sha256'].items():
        _verify_digest(SPLIT / name, expected)
    code = {'a_02_naive_baseline.py': 'scripts/a_02_naive_baseline.py',
            'development_data.py': 'src/eeg_gaze/development_data.py',
            'regression_metrics.py': 'src/eeg_gaze/regression_metrics.py'}
    _require(set(record.get('code_sha256', {})) == set(code), 'Baseline source proof incomplete')
    for name, relative in code.items():
        _verify_digest(ROOT / relative, record['code_sha256'][name])
    _check_metrics(record['metrics'])
    return dict(member_id='A_naive_guessing', kind='part_a_mean', experiment='naive_guessing',
                seed=None, family=None, run_json_path=_relative(path), run_json_sha256=_digest(path),
                checkpoint_path=None, checkpoint_sha256=None, checkpoint_policy='frozen_training_mean',
                mean_train_xy_px=mean, target_dtype='float64',
                expected_validation_metrics=record['metrics'],
                binding=dict(raw_archive_sha256=RAW_SHA256, split_validation_sha256=SPLIT_SHA256,
                             split_artifact_sha256=record['split_artifact_sha256'],
                             code_sha256=record['code_sha256']))


def verify_reference_member(member):
    """Recheck a frozen descriptor against the original artifacts, without loading it."""
    _require(isinstance(member, dict), 'Expected a frozen reference descriptor')
    if member.get('kind') == 'part_a_mean':
        current = discover_mean_baseline()
    else:
        _verify_digest(_path(member['run_json_path']), member['run_json_sha256'])
        current = _member_from_run(_path(member['run_json_path']), member['kind'])
    _require(current == member, 'Frozen reference descriptor no longer matches its artifacts')
    return current


def _check_dataset(dataset):
    _require(getattr(dataset, 'split', None) in ('validation', 'test'),
             'Reference prediction requires a gate-authorized validation/test dataset')
    expected = 3009 if dataset.split == 'validation' else 2779
    _require(len(dataset) == expected and len(dataset.subject_ids) == expected
             and getattr(dataset, 'archive_sha256', None) == RAW_SHA256,
             'Reference dataset differs from the frozen full split')


def _feature_rows(dataset):
    """Read only the rows authorized by the caller, using the published features.

    Test numeric feature IDs are deliberately checked here at release time;
    the old development audit makes no claim about held-out label alignment.
    """
    import numpy as np
    from .classical_development import _feature_headers

    _check_dataset(dataset)
    config_path = ROOT / 'configs/part_a_classical_models.json'
    audit_path = BASE / 'hilbert_audit.json'
    config, audit = _read(config_path), _read(audit_path)
    _verify_digest(audit_path, config['feature_contract']['alignment_audit_sha256'])
    _require(config['feature_contract']['archive_sha256'] == audit['sha256'] == FEATURE_SHA256
             and audit['all_development_xy_exact_by_index'] is True
             and audit['development_subject_id_bijection'] is True
             and audit['test_targets_decoded'] is False and audit['excluded_targets_decoded'] is False,
             'Original published-feature audit is inconsistent')
    _verify_digest(ROOT / 'scripts/a_01b_fetch_audit_hilbert.py', audit['script_sha256'])
    _verify_digest(FEATURE_ARCHIVE, FEATURE_SHA256)
    before = _stat(FEATURE_ARCHIVE)
    indices = np.asarray(dataset.indices)
    _require(indices.shape == (len(dataset),) and indices.dtype == np.dtype('int64')
             and np.all(indices[1:] > indices[:-1]) and indices[0] >= 0 and indices[-1] < 21464,
             'Feature row indices must be the frozen ordered unique int64 indices')
    indices_sha256 = hashlib.sha256(indices.tobytes()).hexdigest()
    fingerprint = (before, dataset.split, indices_sha256, tuple(dataset.subject_ids),
                   _digest(config_path), _digest(audit_path))
    cached = _FEATURE_CACHE.get(dataset)
    if cached is not None and cached[0] == fingerprint:
        return cached[1], cached[2]
    headers = _feature_headers(FEATURE_ARCHIVE)
    _require(_stat(FEATURE_ARCHIVE) == before, 'Feature archive changed during header verification')
    features = labels = None
    try:
        features = np.memmap(FEATURE_ARCHIVE, mode='r', **headers['EEG.npy'])
        labels = np.memmap(FEATURE_ARCHIVE, mode='r', **headers['labels.npy'])
        matrix = np.empty((len(dataset), 258), dtype=np.float64)
        old_map = {float(key): value for key, value in audit['development_subject_id_consistency']
                   ['feature_id_to_physical_subject'].items()}
        id_to_subject, subject_to_id = {}, {}
        for position, source in enumerate(indices):
            _require(int(source) == dataset.source_index(position), 'Dataset source row changed')
            label = np.array(labels[int(source)], dtype=np.float64, copy=True)
            target = dataset.target_xy(position, dtype=np.float64)
            subject = dataset.subject_ids[position]
            _require(np.isfinite(label).all() and np.array_equal(label[1:3], target),
                     'Published-feature XY does not exactly match the authorized raw row')
            identifier = float(label[0])
            _require(id_to_subject.get(identifier, subject) == subject
                     and subject_to_id.get(subject, identifier) == identifier,
                     'Feature numeric IDs and physical subjects are not bijective')
            if dataset.split == 'validation':
                _require(old_map.get(identifier) == subject, 'Validation feature subject audit differs')
            else:
                _require(identifier not in old_map and subject not in old_map.values(),
                         'Held-out feature subject overlaps development subjects/IDs')
            id_to_subject[identifier], subject_to_id[subject] = subject, identifier
            matrix[position] = features[int(source), 0, :]
        _require(np.isfinite(matrix).all() and _stat(FEATURE_ARCHIVE) == before,
                 'Nonfinite features or archive changed during selected-row reads')
        matrix.flags.writeable = False
        evidence = dict(split=dataset.split, rows_checked=len(dataset), raw_archive_sha256=RAW_SHA256,
                        feature_archive_sha256=FEATURE_SHA256, selected_indices_sha256=indices_sha256,
                        audit_sha256=_digest(audit_path), xy_exact_by_index=True,
                        feature_subject_bijection=True,
                        feature_id_to_physical_subject={str(key): value for key, value in id_to_subject.items()},
                        feature_count=258, feature_dtype='float64', scaling=False, pca=False)
        _FEATURE_CACHE[dataset] = (fingerprint, matrix, evidence)
        return matrix, evidence
    finally:
        for array in (features, labels):
            if array is not None:
                array._mmap.close()


def feature_alignment_evidence(dataset):
    """Runtime-only proof of exact label alignment on the authorized selected rows."""
    _, evidence = _feature_rows(dataset)
    return json.loads(json.dumps(evidence, allow_nan=False))


@contextmanager
def _neural_settings(torch):
    old = (torch.get_num_threads(), torch.backends.cuda.matmul.allow_tf32,
           torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
           torch.backends.cudnn.deterministic)
    try:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        yield
    finally:
        torch.set_num_threads(old[0])
        torch.backends.cuda.matmul.allow_tf32 = old[1]
        torch.backends.cudnn.allow_tf32 = old[2]
        torch.backends.cudnn.benchmark = old[3]
        torch.backends.cudnn.deterministic = old[4]


def _predict_neural(member, dataset, device):
    import numpy as np
    import torch
    from .paper_cnns import build_cnn

    environment = member['environment']
    _require(platform.python_version() == environment['python']
             and str(torch.__version__) == environment['torch']
             and np.__version__ == environment['numpy'], 'CNN inference runtime differs from the frozen run')
    target_device = torch.device(device)
    if target_device.type == 'cuda':
        _require(torch.cuda.is_available() and torch.version.cuda == environment['cuda']
                 and torch.backends.cudnn.version() == environment['cudnn'],
                 'CNN CUDA runtime differs from the frozen run')
    path = _path(member['checkpoint_path'])
    _verify_digest(path, member['checkpoint_sha256'])
    before = _stat(path)
    checkpoint = model = inputs = result = None
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        _require(_stat(path) == before and isinstance(checkpoint, dict), 'CNN checkpoint changed while loading')
        _sealed(checkpoint)
        _require(checkpoint.get('checkpoint_version') == 2
                 and checkpoint.get('binding') == member['binding']
                 and checkpoint.get('model_name') == member['experiment']
                 and checkpoint.get('seed') == member['seed']
                 and checkpoint.get('epoch') == member['epoch']
                 and checkpoint.get('training_finished') is True
                 and checkpoint.get('code_and_protocol_sha256') == member['binding']['code_and_protocol_sha256'],
                 'CNN LAST checkpoint schema/binding/stopping state differs')
        history = checkpoint.get('history')
        record = _read(_path(member['run_json_path']))
        _require(history == record['history'] and history[-1]['validation_metrics']
                 == member['expected_validation_metrics']
                 and checkpoint.get('best_validation_mse') == record['best_validation_mse']
                 and checkpoint.get('stale_epochs') == record['stale_epochs'],
                 'CNN checkpoint/report history or stopping state differs')
        with _neural_settings(torch), torch.random.fork_rng(devices=[]):
            model = build_cnn(member['experiment'])
            model.load_state_dict(checkpoint['model'], strict=True)
            model.to(device=target_device, dtype=torch.float32).eval()
            checkpoint = None
            output = np.empty((len(dataset), 2), dtype=np.float32)
            with torch.inference_mode(), torch.autocast(device_type=target_device.type, enabled=False):
                for start in range(0, len(dataset), 64):
                    stop = min(start + 64, len(dataset))
                    batch = [dataset[index][0] for index in range(start, stop)]
                    _require(all(value.shape == (128, 500) and value.dtype == np.float32
                                 and np.isfinite(value).all() for value in batch),
                             'CNN requires unnormalized finite 128x500 float32 EEG')
                    inputs = torch.from_numpy(np.stack(batch)).unsqueeze(1).to(target_device)
                    result = model(inputs)
                    _require(result.shape == (stop - start, 2) and torch.isfinite(result).all().item(),
                             'CNN returned malformed/nonfinite predictions')
                    output[start:stop] = result.cpu().numpy()
        return output
    finally:
        checkpoint = model = inputs = result = None
        gc.collect()
        if target_device.type == 'cuda' and torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def _predict_classical(member, dataset):
    import numpy as np
    from threadpoolctl import threadpool_limits

    config = _read(ROOT / 'configs/part_a_classical_models.json')
    runtime = config['execution_runtime']
    actual = {name: version(name) for name in runtime['package_versions']}
    _require(actual == runtime['package_versions'] == member['environment']
             and list(sys.version_info[:2]) == runtime['python_major_minor']
             and runtime['scaling'] is False and runtime['pca'] is False,
             'Classical inference must use the original pinned environment and unchanged features')
    path = _path(member['checkpoint_path'])
    _verify_digest(path, member['checkpoint_sha256'])
    before = _stat(path)
    bundle = models = estimator = None
    try:
        # Only this registered, digest-verified local artifact is unpickled.
        # External pickle paths and unregistered user-supplied estimators are refused.
        with path.open('rb') as stream:
            bundle = pickle.load(stream)
            _require(stream.read(1) == b'', 'Unexpected trailing data in estimator bundle')
        _require(_stat(path) == before and isinstance(bundle, dict), 'Estimator bundle changed while loading')
        _require(bundle.get('completed_fit') is True and bundle.get('test_evaluated') is False
                 and bundle.get('model_id') == member['experiment'] and bundle.get('seed') == member['seed']
                 and bundle.get('bindings') == member['binding'], 'Classical checkpoint binding differs')
        models = bundle.get('models')
        _require(isinstance(models, list) and len(models) == 2 and models[0] is not models[1],
                 'Expected two independently fitted coordinate estimators')
        classes = dict(knn='KNeighborsRegressor', rbf_svr='SVR', linear_regression='LinearRegression',
                       ridge='Ridge', lasso='Lasso', elastic_net='ElasticNet',
                       random_forest='RandomForestRegressor', gradient_boost='GradientBoostingRegressor',
                       adaboost='AdaBoostRegressor', xgboost='XGBRegressor')
        for estimator in models:
            _require(type(estimator).__name__ == classes[member['experiment']]
                     and type(estimator).__module__.startswith(('sklearn.', 'xgboost.'))
                     and getattr(estimator, 'n_features_in_', None) == 258,
                     'Unexpected fitted estimator type or feature count')
            parameters = estimator.get_params(deep=False)
            _require(all(parameters.get(key) == value for key, value in member['effective_parameters'].items()),
                     'Fitted estimator parameters differ from the recorded model')
        features, _ = _feature_rows(dataset)
        threads = member['cpu_thread_limit']
        _require(type(threads) is int and threads in (1, 2), 'Invalid classical CPU thread limit')
        with threadpool_limits(limits=threads):
            predicted = np.column_stack([estimator.predict(features) for estimator in models])
        _require(predicted.shape == (len(dataset), 2) and np.isfinite(predicted).all(),
                 'Classical estimator returned invalid predictions')
        return predicted
    finally:
        bundle = models = estimator = None
        gc.collect()


def predict_reference(member, dataset, device='cuda'):
    """Infer without fitting, using the descriptor frozen before test release.

    The outer manual workflow owns release authorization, locking, prediction
    persistence and validation-parity checks. This function never opens a split
    independently and never changes an old artifact or the dataset's membership.
    """
    verify_reference_member(member)
    _check_dataset(dataset)
    if member['kind'] == 'part_a_neural':
        return _predict_neural(member, dataset, device)
    if member['kind'] == 'part_a_classical':
        return _predict_classical(member, dataset)
    import numpy as np
    return np.tile(np.asarray(member['mean_train_xy_px'], dtype=np.float64), (len(dataset), 1))
