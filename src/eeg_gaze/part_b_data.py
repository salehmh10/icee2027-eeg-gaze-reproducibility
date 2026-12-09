"""Part B development views and training-only preprocessing/proxy estimates.

No function permits the held-out test split. Views return the unmodified Part A
128 x 500 EEG and measured XY in pixels; callers apply ``apply_transform``.
The proxy is an operational EEG contrast, not measured EOG or a claim that its
regression residual contains only cortical activity. Nothing runs on import.
"""
from __future__ import annotations

import hashlib
import json
import operator
from pathlib import Path

import numpy as np

from .development_data import (CHANNEL_NAMES, DevelopmentDataset,
                               _manifest_metadata, load_development_split)


PREPROCESSING = ('raw', 'train_rms', 'downsample_250', 'train_rms250')
STATE_VERSION = 1
CHANNEL_COUNT = 128
INPUT_TIME_SAMPLES = 500
OCULAR_SITE_NAMES = ('E8', 'E14', 'E17', 'E21', 'E25', 'E125', 'E126', 'E127', 'E128')
# Lasnick, Hancock & Hoeft (2023), Acquisition: explicitly identifies these
# nine HydroCel 128 sites as forehead/canthi EOG sites. This establishes the
# electrode list, not that our contrasts isolate ocular sources in EEGEyeNet.
OCULAR_SITE_SOURCE = 'https://doi.org/10.1371/journal.pone.0292330'
MANUFACTURER_MAP_SOURCE = (
    'https://www.egi.com/images/stories/manuals/'
    'geodesic-sensor-nets-hydrocel-128-channel-map-rev-56.pdf'
)
PROXY_DESCRIPTION = (
    'Eight fixed Helmert contrasts within nine published HydroCel ocular sites; '
    'heuristic EEG proxies with no left/right/vertical-axis or pure-EOG claim. '
    'The original-unit contrast weights sum to zero. Ridge-predicted EEG and '
    'its residual are operational components, not verified source separation.'
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be an integer, not Boolean')
    return operator.index(value)


class DevelopmentView:
    """Owned subset of one immutable development loader.

    Each view owns its own loader, including the two screen views. ``close``
    therefore cannot invalidate its sibling. Closing is final for this view;
    callers should close both views, preferably using their context managers.
    ``indices`` and ``source_index`` refer to original archive rows, whereas
    item indices address this view. ``subject_ids`` is aligned with its rows.
    """

    channel_names = CHANNEL_NAMES
    channel_count = CHANNEL_COUNT
    time_samples = INPUT_TIME_SAMPLES
    sampling_rate_hz = 500

    def __init__(self, base, positions, *, profile, role):
        _require(isinstance(base, DevelopmentDataset), 'An immutable development loader is required')
        _require(base.split in ('train', 'validation'), 'Test data are prohibited')
        _require(profile in ('screen', 'full') and role in ('train', 'validation'),
                 'Unknown development view role or profile')
        _require(base.split == ('train' if profile == 'screen' else role),
                 'View role conflicts with its frozen source split')
        chosen = tuple(_integer(i, 'View position') for i in positions)
        _require(chosen and all(0 <= i < len(base) for i in chosen)
                 and all(a < b for a, b in zip(chosen, chosen[1:])),
                 'View positions must be nonempty, increasing, unique and in range')
        self._base = base
        self._positions = chosen
        self._closed = False
        self.profile = profile
        self.split = role
        self.source_split = base.split
        self.subject_ids = tuple(base.subject_ids[i] for i in chosen)
        self.subjects = tuple(sorted(set(self.subject_ids)))
        self.archive_sha256 = base.archive_sha256
        self.protocol_id = base.protocol_id

    def __len__(self):
        return len(self._positions)

    def _position(self, index):
        if self._closed:
            raise RuntimeError('Development view is closed')
        position = _integer(index, 'View index')
        if not 0 <= position < len(self):
            raise IndexError('Development view index out of range')
        return position

    def __getitem__(self, index):
        return self._base[self._positions[self._position(index)]]

    def source_index(self, index):
        return self._base.source_index(self._positions[self._position(index)])

    def subject_id(self, index):
        return self.subject_ids[self._position(index)]

    @property
    def indices(self):
        result = np.asarray([self.source_index(i) for i in range(len(self))], dtype=np.int64)
        result.flags.writeable = False
        return result

    def close(self):
        if not self._closed:
            self._base.close()
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError('Development view is closed')
        return self

    def __exit__(self, *args):
        self.close()


def _subject_list(prepared, key, count):
    values = prepared.get(key)
    _require(isinstance(values, (list, tuple)) and len(values) == count
             and all(isinstance(s, str) and s for s in values), f'Invalid {key}')
    _require(list(values) == sorted(set(values)), f'{key} must be sorted and unique')
    return tuple(values)


def _prepared_path(root, prepared, key):
    value = prepared.get(key)
    _require(isinstance(value, (str, Path)) and str(value), f'Missing {key}')
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _verify_prepared_components(split_dir, archive, prepared, fit_subjects, inner_subjects):
    """Rebind inner component groups using metadata, never decoding target fields."""
    _require(prepared.get('schema_version') == 1 and prepared.get('status') == 'prepared',
             'Expected a completed Part B preparation manifest')
    _require(all(prepared.get(flag) is False for flag in ('test_arrays_accessed', 'test_evaluated')),
             'Preparation violates the sealed-test contract')
    validation_payload = (split_dir / 'validation.json').read_bytes()
    _require(hashlib.sha256(validation_payload).hexdigest() == prepared.get('validation_sha256'),
             'Prepared A0 validation binding changed')
    validation = json.loads(validation_payload)
    _require(validation.get('status') == 'passed' and validation.get('accepted_for_training') is True
             and validation.get('require_unambiguous_subject_identity') is True,
             'A passed strict-identity certificate is required')
    _require(validation.get('archive_sha256') == prepared.get('archive_sha256'),
             'Prepared source hash differs from A0')
    bound = validation['input_artifact_sha256']
    _require(prepared.get('input_artifact_sha256') == bound, 'Prepared proof bindings differ from A0')
    manifest_payload = (split_dir / 'split_manifest.json').read_bytes()
    _require(hashlib.sha256(manifest_payload).hexdigest() == bound.get('split_manifest.json'),
             'A0 manifest binding changed')
    policy, rows = _manifest_metadata(manifest_payload)
    _require(Path(policy['archive_path']).resolve() == archive
             and policy.get('archive_sha256') == prepared.get('archive_sha256'),
             'Prepared archive path/hash differs from the frozen manifest')
    training_rows = [row for row in rows if row['split'] == 'train']
    components = {row['component_id'] for row in training_rows}
    groups = {name: set(policy['subject_components'][name]) for name in components}
    train_subjects = set(fit_subjects) | set(inner_subjects)
    _require(groups and all(group and group <= train_subjects for group in groups.values())
             and set().union(*groups.values()) == train_subjects
             and sum(map(len, groups.values())) == len(train_subjects),
             'Frozen training components must partition the prepared training identities')
    _require(set(prepared.get('train_subjects', [])) == train_subjects,
             'Prepared original training identities differ')
    recorded = prepared.get('train_component_groups')
    _require(isinstance(recorded, dict) and set(recorded) == set(groups),
             'Prepared training component keys differ from A0')
    for name, group in groups.items():
        listed = recorded[name]
        _require(isinstance(listed, list) and all(isinstance(s, str) for s in listed)
                 and len(listed) == len(group) and set(listed) == group,
                 f'Prepared source component differs from A0: {name}')
        _require(group <= set(fit_subjects) or group <= set(inner_subjects),
                 f'Conservative source component crosses the inner partition: {name}')
    for key, subjects in (('inner_fit_components', fit_subjects),
                          ('inner_validation_components', inner_subjects)):
        expected = {name for name, group in groups.items() if group <= set(subjects)}
        actual = prepared.get(key)
        _require(isinstance(actual, list) and all(isinstance(s, str) for s in actual)
                 and len(actual) == len(expected) and set(actual) == expected,
                 f'Invalid prepared component assignment: {key}')


def _verify_partition(view, prepared, name):
    indices = [view.source_index(i) for i in range(len(view))]
    encoded = json.dumps(indices, separators=(',', ':')).encode('ascii')
    expected = prepared.get('partition_bindings', {}).get(name, {})
    _require(expected.get('sample_count') == len(indices)
             and expected.get('indices_sha256') == hashlib.sha256(encoded).hexdigest()
             and expected.get('indices_encoding') == 'UTF-8 JSON integer list with compact separators',
             f'Prepared source-row partition binding differs: {name}')


def load_views(root: Path, profile: str, prepared: dict):
    """Return owned raw train/validation views; reject other profiles first.

    ``prepared`` supplies archive_path, split_dir, inner_fit_subjects and
    inner_validation_subjects. Its inner lists must partition the twenty
    original training identities into sixteen and four. Screen never opens
    the original validation loader. Full keeps all original train/validation
    rows and requires disjoint published-identity sets (20/4). Conservative
    A0 source components must remain whole inside the inner 16/4 partition;
    these components do not prove distinct biological persons.
    The underlying loader verifies archive/split bindings without decoding
    test targets; this module never opens a source archive directly.
    """
    _require(profile in ('screen', 'full'), 'Only screen/full development profiles are allowed; test is sealed')
    _require(isinstance(prepared, dict), 'A prepared development manifest is required')
    fit_subjects = _subject_list(prepared, 'inner_fit_subjects', 16)
    inner_subjects = _subject_list(prepared, 'inner_validation_subjects', 4)
    _require(not set(fit_subjects) & set(inner_subjects), 'Inner subject sets overlap')
    root = Path(root).resolve()
    archive = _prepared_path(root, prepared, 'archive_path')
    split_dir = _prepared_path(root, prepared, 'split_dir')
    _verify_prepared_components(split_dir, archive, prepared, fit_subjects, inner_subjects)
    bases = []
    try:
        train_base = load_development_split(archive, split_dir, 'train')
        bases.append(train_base)
        original_train_subjects = set(train_base.subject_ids)
        _require(len(original_train_subjects) == 20
                 and (set(fit_subjects) | set(inner_subjects)) == original_train_subjects,
                 'Inner lists must exactly partition the twenty frozen training subjects')
        _require(train_base.archive_sha256 == prepared['archive_sha256'], 'Prepared archive identity differs')
        _verify_partition(train_base, prepared, 'train')
        validation_base = load_development_split(
            archive, split_dir, 'train' if profile == 'screen' else 'validation')
        bases.append(validation_base)
        _require(train_base.archive_sha256 == validation_base.archive_sha256,
                 'Development views bind different source archives')
        if profile == 'screen':
            _require(np.array_equal(train_base.indices, validation_base.indices)
                     and train_base.subject_ids == validation_base.subject_ids,
                     'Training loader changed while constructing inner views')
            train_positions = [i for i, s in enumerate(train_base.subject_ids) if s in fit_subjects]
            validation_positions = [i for i, s in enumerate(validation_base.subject_ids) if s in inner_subjects]
        else:
            validation_subjects = set(validation_base.subject_ids)
            _require(len(validation_subjects) == 4 and not original_train_subjects & validation_subjects
                     and validation_subjects == set(prepared.get('validation_subjects', [])),
                     'Full profile requires four held-out development validation subjects')
            train_positions = range(len(train_base))
            validation_positions = range(len(validation_base))
        train_view = DevelopmentView(train_base, train_positions, profile=profile, role='train')
        validation_view = DevelopmentView(validation_base, validation_positions, profile=profile, role='validation')
        _require(not set(train_view.subject_ids) & set(validation_view.subject_ids), 'View subjects overlap')
        _require(not set(train_view.indices) & set(validation_view.indices), 'View source rows overlap')
        _verify_partition(train_view, prepared, 'inner_fit' if profile == 'screen' else 'train')
        _verify_partition(validation_view, prepared, 'inner_validation' if profile == 'screen' else 'validation')
        return train_view, validation_view
    except BaseException:
        for base in bases:
            base.close()
        raise


def make_proxy_matrix(channels=128):
    """Return K=8 zero-sum orthonormal contrasts in E1..E128 order.

    Helmert row j contrasts the mean of the first j+1 listed sites with the
    next site. The basis spans within-list differences and assigns no ocular
    movement axes. Zero-sum rows cancel an arbitrary shared reference trace.
    """
    _require(_integer(channels, 'channels') == CHANNEL_COUNT, 'Proxy requires E1..E128')
    sites = [CHANNEL_NAMES.index(name) for name in OCULAR_SITE_NAMES]
    matrix = np.zeros((len(sites) - 1, CHANNEL_COUNT), dtype=np.float64)
    for row in range(len(sites) - 1):
        width = row + 1
        denominator = np.sqrt(width * (width + 1))
        matrix[row, sites[:width]] = 1.0 / denominator
        matrix[row, sites[width]] = -width / denominator
    return matrix.astype(np.float32)


def _fit_positions(view, max_fit_samples):
    budget = _integer(max_fit_samples, 'max_fit_samples')
    subjects = tuple(sorted(set(view.subject_ids)))
    _require(budget >= len(subjects), 'Fit budget must include at least one sample per training subject')
    by_subject = {subject: [] for subject in subjects}
    for position, subject in enumerate(view.subject_ids):
        by_subject[subject].append(position)
    counts = {subject: 0 for subject in subjects}
    remaining = min(budget, len(view))
    while remaining:
        for subject in subjects:
            if remaining and counts[subject] < len(by_subject[subject]):
                counts[subject] += 1
                remaining -= 1
    selected = []
    for subject in subjects:
        positions = by_subject[subject]
        # Fixed evenly spaced locations in source order, with no target access.
        offsets = np.linspace(0, len(positions) - 1, counts[subject], dtype=np.int64)
        selected.extend(positions[int(offset)] for offset in offsets)
    return tuple(sorted(selected))


def _transform_parameters(state):
    _require(isinstance(state, dict) and state.get('schema_version') == STATE_VERSION,
             'Unsupported preprocessing state')
    name = state.get('preprocessing')
    _require(name in PREPROCESSING, 'Unknown preprocessing variant')
    scale = np.asarray(state.get('rms_scale'), dtype=np.float64)
    _require(scale.shape == (CHANNEL_COUNT,) and np.isfinite(scale).all() and np.all(scale > 0),
             'Invalid training RMS scale')
    if name not in ('train_rms', 'train_rms250'):
        _require(np.array_equal(scale, np.ones(CHANNEL_COUNT)), 'Unscaled variants require unit scales')
    downsample = name in ('downsample_250', 'train_rms250')
    _require(state.get('time_samples') == (250 if downsample else INPUT_TIME_SAMPLES),
             'Time dimension disagrees with preprocessing variant')
    return scale, downsample


def apply_transform(eeg, state):
    """Apply frozen scales and optional antialiased 500 -> 250 Hz resampling.

    No per-window or per-channel mean is removed. Resampling uses scipy's
    polyphase low-pass FIR, Kaiser beta=5, with explicit linear-extrapolation
    boundary padding within each window; no adjacent trials are accessed.
    """
    scale, downsample = _transform_parameters(state)
    values = np.asarray(eeg, dtype=np.float64)
    _require(values.shape == (CHANNEL_COUNT, INPUT_TIME_SAMPLES) and np.isfinite(values).all(),
             'Expected finite raw EEG of shape (128, 500)')
    values = values / scale[:, None]
    if downsample:
        from scipy.signal import resample_poly
        values = resample_poly(values, up=1, down=2, axis=-1,
                               window=('kaiser', 5.0), padtype='line')
    result = np.array(values, dtype=np.float32, order='C', copy=True)
    _require(result.shape == (CHANNEL_COUNT, state['time_samples']) and np.isfinite(result).all(),
             'Preprocessing produced an invalid sample')
    return result


def fit_transform_state(train_view, preprocessing: str, *, max_fit_samples: int = 512):
    """Fit scales and a small EEG-to-proxy ridge regression on train only.

    Uses at most max_fit_samples, allocated evenly across training subjects,
    then evenly within each subject's source order. Both fitting passes use
    exactly those recorded rows. XY is not used by either fit. Scales are
    uncentered channel RMS; regression includes a single training-set intercept.
    All returned arrays are lists suitable for canonical JSON serialization.
    """
    _require(isinstance(train_view, DevelopmentView) and train_view.split == 'train'
             and train_view.source_split == 'train' and not train_view._closed,
             'Preprocessing/projection fitting requires an open training view; validation/test are prohibited')
    _require(preprocessing in PREPROCESSING, 'Unknown preprocessing variant')
    _require(tuple(train_view.channel_names) == CHANNEL_NAMES, 'Unexpected channel identity/order')
    positions = _fit_positions(train_view, max_fit_samples)
    scale = np.ones(CHANNEL_COUNT, dtype=np.float64)
    if preprocessing in ('train_rms', 'train_rms250'):
        squares = np.zeros(CHANNEL_COUNT, dtype=np.float64)
        time_count = 0
        for position in positions:
            eeg, _ = train_view[position]
            values = np.asarray(eeg, dtype=np.float64)
            squares += np.einsum('ct,ct->c', values, values)
            time_count += values.shape[1]
        scale = np.maximum(np.sqrt(squares / time_count), 1e-8)
    downsample = preprocessing in ('downsample_250', 'train_rms250')
    state = {
        'schema_version': STATE_VERSION, 'preprocessing': preprocessing,
        'profile': train_view.profile, 'source_split': 'train',
        'archive_sha256': train_view.archive_sha256,
        'channel_names': list(CHANNEL_NAMES), 'input_time_samples': INPUT_TIME_SAMPLES,
        'input_sampling_hz': 500, 'sampling_hz': 250 if downsample else 500,
        'time_samples': 250 if downsample else INPUT_TIME_SAMPLES,
        'rms_scale': scale.tolist(), 'rms_floor': 1e-8, 'demean': False,
        'fit_subject_ids': list(train_view.subjects),
        'fit_source_indices': [train_view.source_index(i) for i in positions],
        'fit_sample_subject_ids': [train_view.subject_id(i) for i in positions],
        'fit_sample_count': len(positions), 'max_fit_samples': int(max_fit_samples),
        'fit_selection': 'subject-balanced quotas; evenly spaced source-order rows; no target selection',
        'resampling': {'enabled': downsample, 'method': 'scipy.signal.resample_poly',
                       'up': 1, 'down': 2, 'window': ['kaiser', 5.0], 'padtype': 'line'},
    }
    raw_matrix = make_proxy_matrix().astype(np.float64)
    # x_transformed = x_raw / scale. Multiplication by scale restores the
    # raw-unit contrast before row normalization, preserving cancellation of
    # a shared raw reference trace even with unequal per-channel RMS scales.
    matrix = raw_matrix * scale[None, :]
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    k = matrix.shape[0]
    mean_eeg = np.zeros(CHANNEL_COUNT, dtype=np.float64)
    mean_proxy = np.zeros(k, dtype=np.float64)
    cross = np.zeros((CHANNEL_COUNT, k), dtype=np.float64)
    covariance = np.zeros((k, k), dtype=np.float64)
    count = 0
    for position in positions:
        eeg, _ = train_view[position]
        values = apply_transform(eeg, state).astype(np.float64)
        proxies = matrix @ values
        batch_count = values.shape[1]
        batch_mean_eeg = values.mean(axis=1)
        batch_mean_proxy = proxies.mean(axis=1)
        centered_eeg = values - batch_mean_eeg[:, None]
        centered_proxy = proxies - batch_mean_proxy[:, None]
        delta_eeg = batch_mean_eeg - mean_eeg
        delta_proxy = batch_mean_proxy - mean_proxy
        combined = count + batch_count
        correction = count * batch_count / combined
        cross += centered_eeg @ centered_proxy.T + correction * np.outer(delta_eeg, delta_proxy)
        covariance += centered_proxy @ centered_proxy.T + correction * np.outer(delta_proxy, delta_proxy)
        mean_eeg += delta_eeg * (batch_count / combined)
        mean_proxy += delta_proxy * (batch_count / combined)
        count = combined
    cross /= count
    covariance /= count
    ridge = max(float(np.trace(covariance) / k) * 1e-6, 1e-12)
    coefficients = np.linalg.solve(covariance + ridge * np.eye(k), cross.T).T
    _require(np.isfinite(coefficients).all(), 'Nonfinite training projection')
    state['projection'] = {
        'proxy_matrix': matrix.tolist(), 'eeg_mean': mean_eeg.tolist(),
        'proxy_mean': mean_proxy.tolist(), 'coefficients': coefficients.tolist(),
        'raw_proxy_matrix': raw_matrix.tolist(), 'ocular_site_names': list(OCULAR_SITE_NAMES),
        'site_source': OCULAR_SITE_SOURCE, 'manufacturer_map_source': MANUFACTURER_MAP_SOURCE,
        'description': PROXY_DESCRIPTION, 'fit_time_points': count,
        'ridge': ridge, 'ridge_relative': 1e-6, 'ridge_floor': 1e-12,
        'fit_target': 'transformed EEG, never gaze XY',
        'formula': 'proxy = W @ EEG; estimate = eeg_mean + coefficients @ (proxy - proxy_mean); residual = EEG - estimate',
    }
    return state


def projection_for_model(state):
    """Return an independent JSON-compatible projection for transformed EEG."""
    _transform_parameters(state)
    projection = state.get('projection')
    _require(isinstance(projection, dict), 'Missing training-fitted projection')
    matrix = np.asarray(projection.get('proxy_matrix'), dtype=np.float64)
    _require(matrix.shape == (len(OCULAR_SITE_NAMES) - 1, CHANNEL_COUNT), 'Invalid proxy matrix shape')
    shapes = {'proxy_matrix': matrix.shape, 'eeg_mean': (CHANNEL_COUNT,),
              'proxy_mean': (matrix.shape[0],), 'coefficients': (CHANNEL_COUNT, matrix.shape[0])}
    result = {}
    for name, shape in shapes.items():
        value = np.asarray(projection.get(name), dtype=np.float64)
        _require(value.shape == shape and np.isfinite(value).all(), f'Invalid projection field: {name}')
        result[name] = value.tolist()
    return result
