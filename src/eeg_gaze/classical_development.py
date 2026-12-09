"""Published 258-feature classical baselines, sealed to frozen development rows."""
from __future__ import annotations

import hashlib
import json
import math
import operator
from pathlib import Path
import struct
import zipfile

import numpy as np

from .data.io import sha256_file
from .development_data import load_development_split, _stat_key, _verified_archive_hash

FEATURE_SHA256 = '299dab9884cf94fa627a76ab1c001276676722f3312ad217c72fa1b7fd3d6492'
SEEDS = (11, 22, 33, 44, 55)
MODEL_IDS = ('knn', 'rbf_svr', 'linear_regression', 'ridge', 'lasso', 'elastic_net',
             'random_forest', 'gradient_boost', 'adaboost', 'xgboost')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _feature_headers(path):
    result = {}
    with zipfile.ZipFile(path) as archive, path.open('rb') as stream:
        require(len(archive.infolist()) == 2 and set(archive.namelist()) == {'EEG.npy', 'labels.npy'},
                'Unexpected feature archive members')
        for name in ('EEG.npy', 'labels.npy'):
            info = archive.getinfo(name)
            require(info.compress_type == zipfile.ZIP_STORED and not info.flag_bits & 1,
                    'Feature members must be stored and unencrypted')
            stream.seek(info.header_offset)
            local = stream.read(30)
            require(len(local) == 30 and local[:4] == b'PK\x03\x04', 'Invalid feature ZIP header')
            names, extra = struct.unpack_from('<HH', local, 26)
            start = info.header_offset + 30 + names + extra
            stream.seek(start)
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError('Unsupported feature NPY header')
            offset = stream.tell()
            require(not fortran and dtype.str == '<f8' and not dtype.hasobject,
                    'Expected numeric C-order float64 features')
            require(offset-start+math.prod(shape)*dtype.itemsize == info.file_size,
                    'Feature NPY size mismatch')
            result[name] = dict(shape=shape, dtype=dtype.str, offset=offset)
    require(result['EEG.npy']['shape'] == (21464, 1, 258)
            and result['labels.npy']['shape'] == (21464, 3), 'Unexpected feature schema')
    return result


class ClassicalDevelopmentDataset:
    """Access only rows already authorized by a DevelopmentDataset.

    The published feature ordering and all 258 features are retained. Returning
    copied float64 rows prevents mutation of the read-only official archive.
    """
    feature_count = 258

    def __init__(self, development, archive, descriptors, subject_to_id, stat, bindings):
        self._development = development
        self._archive = archive
        self._stat = stat
        self._subject_to_id = subject_to_id
        self._features = np.memmap(archive, mode='r', **descriptors['EEG.npy'])
        self._labels = np.memmap(archive, mode='r', **descriptors['labels.npy'])
        self.subject_ids = development.subject_ids
        self.split = development.split
        self.bindings = bindings

    def __len__(self):
        return len(self._development)

    @property
    def indices(self):
        return self._development.indices

    def __getitem__(self, index):
        if isinstance(index, (bool, np.bool_)):
            raise TypeError('Index must be an integer, not Boolean')
        position = operator.index(index)
        if not 0 <= position < len(self):
            raise IndexError('Development row out of range')
        require(_stat_key(self._archive) == self._stat, 'Feature archive changed after verification')
        source = self._development.source_index(position)
        target = self._development.target_xy(position, dtype=np.float64)
        label = self._labels[source]
        expected_id = self._subject_to_id[self.subject_ids[position]]
        require(label[0] == expected_id and np.array_equal(label[1:3], target),
                'Feature label/subject alignment changed at selected development row')
        values = np.array(self._features[source, 0, :], dtype=np.float64, copy=True)
        require(values.shape == (258,) and np.isfinite(values).all(), 'Nonfinite or malformed development features')
        return values, target

    def materialize(self):
        features = np.empty((len(self), 258), dtype=np.float64)
        targets = np.empty((len(self), 2), dtype=np.float64)
        for index in range(len(self)):
            features[index], targets[index] = self[index]
        return features, targets

    def close(self):
        for array in (self._features, self._labels):
            if array is not None:
                array._mmap.close()
        self._features = self._labels = None
        self._development.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def load_classical_development_split(raw_archive, feature_archive, split_dir, audit_path, config_path, split):
    # Reject held-out access before touching any path or file.
    if split not in ('train', 'validation'):
        raise ValueError('Only train and validation are available; test is sealed')
    feature_archive, audit_path, config_path = map(Path, (feature_archive, audit_path, config_path))
    config_bytes, audit_bytes = config_path.read_bytes(), audit_path.read_bytes()
    config, audit = json.loads(config_bytes), json.loads(audit_bytes)
    contract = config['feature_contract']
    require(contract['status'] == 'ready_development_published_features',
            'Published feature contract is not ready')
    audit_hash = hashlib.sha256(audit_bytes).hexdigest()
    require(contract['alignment_audit_sha256'] == audit_hash, 'Alignment audit is not bound to config')
    require(contract['archive_sha256'] == audit['sha256'] == FEATURE_SHA256,
            'Feature archive digest differs from the verified official file')
    require(audit['zip_crc_valid'] and audit['archive_stat_stable']
            and audit['all_development_xy_exact_by_index'] and audit['development_subject_id_bijection'],
            'Required feature/development alignment proof missing')
    require(audit['test_targets_decoded'] is False and audit['excluded_targets_decoded'] is False,
            'Alignment audit violated sealed targets')
    require(sha256_file(Path(__file__).resolve().parents[2] / 'scripts/a_01b_fetch_audit_hilbert.py')
            == audit['script_sha256'], 'Feature audit code changed after audit')
    require(sha256_file(Path(split_dir) / 'validation.json') == audit['split_validation_sha256'],
            'Frozen split validation changed since feature audit')
    stat = _verified_archive_hash(feature_archive.resolve(), FEATURE_SHA256)
    headers = _feature_headers(feature_archive)
    require(_stat_key(feature_archive.resolve()) == stat, 'Feature archive changed while reading headers')
    development = load_development_split(Path(raw_archive), Path(split_dir), split)
    try:
        proof = audit['development_alignment'][split]
        require(proof['rows_checked'] == len(development)
                and proof['raw_archive_sha256'] == development.archive_sha256
                and proof['selected_indices_sha256'] == hashlib.sha256(development.indices.tobytes()).hexdigest(),
                'Feature audit rows differ from frozen development view')
        consistency = audit['development_subject_id_consistency']
        mapping = consistency['feature_id_to_physical_subject']
        require(len(set(mapping.values())) == len(mapping), 'Feature subject mapping is not one-to-one')
        subject_to_id = {subject: float(identifier) for identifier, subject in mapping.items()}
        require(set(development.subject_ids) <= subject_to_id.keys(), 'Missing development subject feature ID')
        for identifier, subject in mapping.items():
            if subject in development.subject_ids:
                require(consistency['feature_id_to_split'][identifier] == split, 'Feature ID split differs')
        bindings = dict(archive_sha256=FEATURE_SHA256, raw_archive_sha256=development.archive_sha256,
                        audit_sha256=audit_hash, config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                        split_validation_sha256=audit['split_validation_sha256'])
        return ClassicalDevelopmentDataset(development, feature_archive.resolve(), headers,
                                           subject_to_id, stat, bindings)
    except BaseException:
        development.close()
        raise


def make_estimators(config, model_id, seed, threads=2):
    require(model_id in MODEL_IDS, 'Unknown classical model')
    require(seed in SEEDS and not isinstance(seed, bool), 'Unregistered seed')
    require(isinstance(threads, int) and not isinstance(threads, bool) and 1 <= threads <= 2,
            'Classical CPU threads must be 1 or 2')
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
    from sklearn.svm import SVR
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
    classes = dict(knn=KNeighborsRegressor, rbf_svr=SVR, linear_regression=LinearRegression,
                   ridge=Ridge, lasso=Lasso, elastic_net=ElasticNet,
                   random_forest=RandomForestRegressor, gradient_boost=GradientBoostingRegressor,
                   adaboost=AdaBoostRegressor)
    if model_id == 'xgboost':
        from xgboost import XGBRegressor
        classes['xgboost'] = XGBRegressor
    row = next(model for model in config['models'] if model['id'] == model_id)
    require(row['status'] == 'ready_development_published_features', 'Model feature contract is blocked')
    require(row['target_strategy'] == 'two_independent_single_output_estimators',
            'The official baseline requires independent X and Y estimators')
    parameters = dict(row['effective_hyperparameters'])
    # XGBoost's eta is the documented alias of learning_rate, but sklearn's
    # get_params exposes only the latter unless eta was supplied via **kwargs.
    additions = {}
    if model_id == 'xgboost' and 'eta' in parameters:
        require('learning_rate' not in parameters, 'Ambiguous XGBoost learning-rate aliases')
        parameters['learning_rate'] = parameters.pop('eta')
        additions['parameter_alias'] = {'eta': 'learning_rate'}
    prototype = classes[model_id]()
    accepted = prototype.get_params(deep=False)
    require(set(parameters) <= accepted.keys(), 'Unsupported paper/model parameter')
    if 'random_state' in accepted:
        parameters['random_state'] = additions['random_state'] = seed
    if 'n_jobs' in accepted:
        parameters['n_jobs'] = additions['n_jobs'] = threads
    models = [classes[model_id](**parameters) for _ in range(2)]
    return models, parameters, additions


def validate_training_arrays(features, targets, *, feature_count=258):
    """Refuse malformed/nonfinite data before a potentially long CPU fit."""
    require(isinstance(features, np.ndarray) and isinstance(targets, np.ndarray),
            'Training arrays must be NumPy arrays')
    require(features.ndim == 2 and features.shape[1] == feature_count
            and targets.shape == (len(features), 2) and len(features) > 0,
            'Expected nonempty N x 258 features and N x 2 targets')
    require(features.dtype == np.float64 and targets.dtype == np.float64,
            'Classical published features and targets must retain float64 precision')
    require(np.isfinite(features).all() and np.isfinite(targets).all(),
            'Nonfinite classical features or targets')


def fit_xy_estimators(models, features, targets, *, before_coordinate=None, after_coordinate=None):
    """Fit two independent coordinates with no validation/test argument.

    Callbacks allow the runner to persist a completed coordinate and check a
    stop request between fits. Ctrl+C can interrupt fitting; an interrupted
    coordinate is never written as a completed checkpoint.
    """
    require(len(models) == 2 and models[0] is not models[1],
            'Two independent estimators are required')
    validate_training_arrays(features, targets)
    for coordinate, model in enumerate(models):
        if before_coordinate is not None:
            before_coordinate(coordinate)
        model.fit(features, targets[:, coordinate])
        if after_coordinate is not None:
            after_coordinate(coordinate, model)


def predict_xy_estimators(models, features):
    require(len(models) == 2 and isinstance(features, np.ndarray)
            and features.ndim == 2 and features.shape[1] == 258 and len(features) > 0
            and features.dtype == np.float64 and np.isfinite(features).all(),
            'Expected two estimators and finite float64 N x 258 features')
    predicted = np.column_stack([model.predict(features) for model in models])
    require(predicted.shape == (len(features), 2) and np.isfinite(predicted).all(),
            'Model returned invalid coordinate predictions')
    return predicted
