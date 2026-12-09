"""C stage 1: frozen inner-TRAIN access and population standardization.

Nothing runs on import. There is no model, optimizer, fitting epoch or held-out
signal access in this module. EEG is E1..E128 in original units, 500 Hz, 500
samples; Cz is omitted. Continuous measured gaze is read from labels.npy, never
from the nominal stimulus coordinates used to stratify the split.

The original NPZ contains ZIP_STORED members and can be mapped without unpacking
or copying the archive. Archive identity verification streams all file bytes,
including opaque held-out bytes, but only selected inner-TRAIN rows are decoded
or used. No routine here permits a validation/test signal view.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import operator
from pathlib import Path
import sys

import numpy as np

from .data.io import sha256_file
from .development_data import (
    CHANNEL_NAMES, PROTOCOL_ID, _manifest_metadata, _member_headers,
    _stat_key, _verified_archive_hash,
)

SPLIT_RELATIVE = 'artifacts/c_generator_split_v1'
NORMALIZATION_RELATIVE = 'artifacts/c_generator_normalization_v1'
C_BUILD_SHA256 = '3e1185a357176b9675a1bb1e3624576c7c117dcdca81d5b31c6ab6bfd0f22ea0'
EXPECTED_COUNTS = {'train': 9656, 'validation': 2051, 'test': 2086}
ALGORITHM = 'c_inner_train_global_channel_population_moments_float64_v1'


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be an integer, not Boolean')
    value = operator.index(value)
    _require(value >= minimum, f'{name} must be >= {minimum}')
    return value


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False) + '\n').encode('utf-8')


def _relative_path(root, relative):
    _require(isinstance(relative, str) and not Path(relative).is_absolute(),
             'Artifact binding must be relative')
    path = (root / relative).resolve()
    _require(path.is_relative_to(root) and path != root, 'Artifact binding escapes project root')
    return path


def _read_bound(path, expected):
    payload = path.read_bytes()
    _require(hashlib.sha256(payload).hexdigest() == expected, f'Frozen artifact changed: {path}')
    return payload


def _verify_bindings(root, binding):
    for relative, expected in binding.items():
        _require(sha256_file(_relative_path(root, relative)) == expected,
                 f'Frozen artifact changed: {relative}')


def _code_binding(root):
    names = ('src/eeg_gaze/c_generator_data.py', 'src/eeg_gaze/development_data.py',
             'src/eeg_gaze/data/io.py', 'scripts/data/c_01_fit_generator_normalization.py')
    return {name: sha256_file(_relative_path(root, name)) for name in names}


@dataclass(frozen=True)
class GeneratorDataSpec:
    root: Path
    archive_path: Path
    archive_sha256: str
    archive_shape: tuple[int, int, int]
    train_indices: np.ndarray
    train_subject_ids: tuple[str, ...]
    stored_label_ids: tuple[int, ...]
    subject_to_index: dict[str, int]
    input_sha256: dict[str, str]


def load_generator_split(root) -> GeneratorDataSpec:
    """Validate metadata only; return exactly the frozen 9,656 training rows.

    Reads no EEG or measured-gaze values. A0 source_match fields are skipped
    lexically by the existing audited metadata parser, not JSON-decoded.
    """
    root = Path(root).resolve()
    split = root / SPLIT_RELATIVE
    build_payload = _read_bound(split / 'build_manifest.json', C_BUILD_SHA256)
    build = json.loads(build_payload)
    certificate_path = split / 'validation.json'
    certificate_payload = certificate_path.read_bytes()
    certificate = json.loads(certificate_payload)
    _require(certificate.get('status') == 'passed' and
             certificate.get('accepted_for_generator_training') is True,
             'Passed independent C split validation is required')
    _require(certificate.get('build_manifest_sha256') == C_BUILD_SHA256 and
             certificate.get('split_counts') == EXPECTED_COUNTS and
             certificate.get('outer_protocol_id') == PROTOCOL_ID,
             'Unsupported or changed C split certificate')
    _require(certificate.get('input_sha256') == build['input_sha256'] and
             certificate.get('output_sha256') == build['output_sha256'],
             'C builder and validator bindings disagree')
    binding = dict(build['input_sha256'])
    for name, expected in build['output_sha256'].items():
        _require(Path(name).name == name, 'Unsafe C output name')
        binding[f'{SPLIT_RELATIVE}/{name}'] = expected
    binding[f'{SPLIT_RELATIVE}/build_manifest.json'] = C_BUILD_SHA256
    binding[f'{SPLIT_RELATIVE}/validation.json'] = hashlib.sha256(certificate_payload).hexdigest()
    binding[build['builder_path']] = build['builder_sha256']
    validator_path = 'scripts/data/c_00b_validate_generator_split.py'
    binding[validator_path] = certificate['validator_sha256']
    _require(certificate.get('builder_sha256') == build['builder_sha256'],
             'C split builder hash mismatch')
    _verify_bindings(root, binding)

    a0 = root / 'artifacts/a0_20261022'
    validation = json.loads(_read_bound(a0 / 'validation.json',
                                       binding['artifacts/a0_20261022/validation.json']))
    _require(validation.get('status') == 'passed' and
             validation.get('accepted_for_training') is True and
             validation.get('require_unambiguous_subject_identity') is True and
             validation.get('source_check', {}).get('source_values_verified') is True,
             'Passed strict-identity A0 signal provenance is required')
    for name, digest in validation['input_artifact_sha256'].items():
        _require(binding.get(f'artifacts/a0_20261022/{name}') == digest,
                 f'C split does not bind the validated A0 artifact: {name}')
    audit_codes = {'src/eeg_gaze/data/split_validation.py': validation['validator_code_sha256']}
    for name, digest in validation['builder_code_sha256'].items():
        _require(name in ('clean_split.py', 'deduplicate.py'), 'Unknown A0 builder')
        audit_codes[f'src/eeg_gaze/data/{name}'] = digest
    _verify_bindings(root, audit_codes)
    binding.update(audit_codes)
    policy, outer_rows = _manifest_metadata(_read_bound(
        a0 / 'split_manifest.json', binding['artifacts/a0_20261022/split_manifest.json']))
    _require(policy.get('protocol_id') == PROTOCOL_ID and
             policy.get('require_unambiguous_subject_identity') is True and
             policy.get('archive_sha256') == validation['archive_sha256'], 'A0 protocol mismatch')
    _require([r['sample_index'] for r in outer_rows] == list(range(len(outer_rows))),
             'A0 row coverage is not canonical')
    outer_train = {r['sample_index']: r for r in outer_rows
                   if r['split'] == 'train' and r['status'] == 'retained'}
    _require(len(outer_train) == 13793, 'Frozen outer training universe changed')
    assignments_payload = _read_bound(split / 'assignments.csv', build['output_sha256']['assignments.csv'])
    assignments = list(csv.DictReader(io.StringIO(assignments_payload.decode('utf-8'))))
    selected = {name: [] for name in EXPECTED_COUNTS}
    seen = set()
    for row in assignments:
        index = int(row['sample_index'])
        _require(index not in seen and index in outer_train, 'Duplicate or unauthorized C source index')
        seen.add(index)
        original = outer_train[index]
        _require(row['inner_split'] in selected and
                 row['subject_id'] == original['subject_id'] and
                 row['component_id'] == original['component_id'] and
                 original['candidate_subject_ids'] == [original['subject_id']] and
                 policy['subject_to_split'].get(original['subject_id']) == 'train' and
                 policy['component_to_split'].get(original['component_id']) == 'train',
                 'C assignment disagrees with strict outer TRAIN identity')
        selected[row['inner_split']].append(index)
    _require(seen == set(outer_train), 'C split must partition the entire outer TRAIN universe')
    indices_payload = _read_bound(split / 'indices.npz', build['output_sha256']['indices.npz'])
    with np.load(io.BytesIO(indices_payload), allow_pickle=False) as stored:
        _require(set(stored.files) == set(EXPECTED_COUNTS), 'Unexpected C index arrays')
        for name, expected_count in EXPECTED_COUNTS.items():
            arr = stored[name]
            _require(arr.dtype == np.dtype('int64') and arr.ndim == 1 and
                     len(arr) == expected_count and np.all(arr[1:] > arr[:-1]) and
                     np.array_equal(arr, selected[name]), f'Invalid {name} indices')
        indices = np.array(stored['train'], dtype=np.int64, copy=True)
    indices.flags.writeable = False
    subjects = tuple(outer_train[int(i)]['subject_id'] for i in indices)
    ids = tuple(_integer(outer_train[int(i)]['stored_label_id'], 'stored label ID') for i in indices)
    subject_names = sorted(set(subjects))
    _require(len(subject_names) == 20, 'Expected 20 published training identity labels')
    subject_to_index = {name: i for i, name in enumerate(subject_names)}
    archive = Path(policy['archive_path']).resolve()
    _require(archive.is_file(), f'Frozen source archive not found: {archive}')
    shape = tuple(validation['archive_schema']['shape'])
    _require(shape == (len(outer_rows), 500, 129), 'Unexpected source array schema')
    return GeneratorDataSpec(root, archive, validation['archive_sha256'], shape, indices,
                             subjects, ids, subject_to_index, binding)


def _normalization_identity(spec):
    return {'algorithm': ALGORITHM, 'fit_split': 'generator_inner_train',
            'fit_sample_count': len(spec.train_indices), 'archive_path': str(spec.archive_path),
            'archive_sha256': spec.archive_sha256, 'input_sha256': spec.input_sha256,
            'channel_names': list(CHANNEL_NAMES), 'omitted_channel': 'Cz',
            'time_samples': 500, 'sampling_rate_hz': 500,
            'subject_to_index': spec.subject_to_index}


def _check_normalization(spec, normalization):
    identity = _normalization_identity(spec)
    _require(normalization.get('schema_version') == 1 and
             all(normalization.get(k) == v for k, v in identity.items()),
             'Normalization belongs to different source data, split, channels or algorithm')
    for kind, size in (('eeg', 128), ('xy', 2)):
        mean = np.asarray(normalization.get(f'{kind}_mean'), dtype=np.float64)
        scale = np.asarray(normalization.get(f'{kind}_std'), dtype=np.float64)
        _require(mean.shape == scale.shape == (size,) and np.isfinite(mean).all() and
                 np.isfinite(scale).all() and np.all(scale > np.finfo(np.float64).eps *
                                                   np.maximum(1.0, np.abs(mean))),
                 f'Invalid or numerically unresolved {kind} scale')
    _require(normalization.get('population_ddof') == 0 and
             normalization.get('eeg_observations_per_channel') == 9656 * 500 and
             normalization.get('xy_observations_per_axis') == 9656 and
             normalization.get('scale_floor_applied') is False,
             'Normalization statistics or scale policy mismatch')


def _train_positions(spec, positions):
    values = list(range(len(spec.train_indices))) if positions is None else list(positions)
    _require(len(values) > 0, 'At least one inner TRAIN position is required')
    checked = [_integer(v, 'logical inner TRAIN position') for v in values]
    _require(max(checked) < len(spec.train_indices), 'Inner TRAIN position out of range')
    _require(len(set(checked)) == len(checked), 'Duplicate inner TRAIN positions are not permitted')
    return np.asarray(checked, dtype=np.int64)


def iter_train_batches(spec, batch_size=32, positions=None, normalization=None, dtype=np.float32):
    """Yield bounded copies; positions refer only to this inner TRAIN view.

    Unnormalized float64 is used for fitting; normalized float32 is suitable for
    the future pilot. All requested positions are checked before mapping data.
    Close the generator if breaking iteration early, to release mappings.
    """
    batch_size = _integer(batch_size, 'batch_size', 1)
    positions = _train_positions(spec, positions)
    dtype = np.dtype(dtype)
    _require(dtype in (np.dtype('float32'), np.dtype('float64')), 'Expected float32 or float64 output')
    if normalization is not None:
        _check_normalization(spec, normalization)
    _verify_bindings(spec.root, spec.input_sha256)
    stamp = _verified_archive_hash(spec.archive_path, spec.archive_sha256)
    descriptors = _member_headers(spec.archive_path)
    _require(tuple(descriptors['EEG.npy']['shape']) == spec.archive_shape and
             _stat_key(spec.archive_path) == stamp, 'Archive changed or source schema mismatch')
    eeg_map = labels_map = None
    try:
        eeg_map = np.memmap(spec.archive_path, mode='r', **descriptors['EEG.npy'])
        labels_map = np.memmap(spec.archive_path, mode='r', **descriptors['labels.npy'])
        for start in range(0, len(positions), batch_size):
            _require(_stat_key(spec.archive_path) == stamp, 'Source archive changed during TRAIN access')
            chosen = positions[start:start + batch_size]
            source = spec.train_indices[chosen]
            eeg = np.empty((len(chosen), 128, 500), dtype=np.float64)
            xy = np.empty((len(chosen), 2), dtype=np.float64)
            subject_index = np.empty(len(chosen), dtype=np.int64)
            for j, (position, index) in enumerate(zip(chosen, source)):
                label = labels_map[int(index)]
                _require(label[0] == spec.stored_label_ids[int(position)],
                         f'Stored identity differs at authorized training row {index}')
                eeg[j] = eeg_map[int(index), :, :128].T
                xy[j] = label[1:3]
                subject_index[j] = spec.subject_to_index[spec.train_subject_ids[int(position)]]
            _require(np.isfinite(eeg).all() and np.isfinite(xy).all(),
                     'Nonfinite EEG or measured gaze in inner TRAIN')
            if normalization is not None:
                eeg -= np.asarray(normalization['eeg_mean'], dtype=np.float64)[None, :, None]
                eeg /= np.asarray(normalization['eeg_std'], dtype=np.float64)[None, :, None]
                xy -= np.asarray(normalization['xy_mean'], dtype=np.float64)
                xy /= np.asarray(normalization['xy_std'], dtype=np.float64)
            eeg = np.asarray(eeg, dtype=dtype, order='C')
            xy = np.asarray(xy, dtype=dtype, order='C')
            _require(np.isfinite(eeg).all() and np.isfinite(xy).all(), 'Transformed TRAIN values overflow')
            _require(_stat_key(spec.archive_path) == stamp, 'Source archive changed during row read')
            yield {'eeg': eeg, 'xy': xy, 'subject_index': subject_index,
                   'source_index': source.copy(), 'train_position': chosen.copy()}
        _require(_stat_key(spec.archive_path) == stamp, 'Source archive changed during TRAIN access')
    finally:
        for array in (eeg_map, labels_map):
            if array is not None:
                array._mmap.close()


def load_train_subset(spec, count=32, seed=20261104, normalization=None):
    """Deterministic, subject-balanced pilot subset; no task/outcome selection.

    Round-robin allocation over a seeded order of subject IDs gives every ID
    coverage when count >= 20. Smaller subsets cover a seeded subset of IDs.
    Each subject's rows are independently permuted; no row is repeated.
    """
    count = _integer(count, 'count', 1)
    seed = _integer(seed, 'seed')
    _require(count <= len(spec.train_indices), 'Subset exceeds inner TRAIN')
    rng = np.random.default_rng(seed)
    names = list(spec.subject_to_index)
    rng.shuffle(names)
    pools = {name: list(rng.permutation([i for i, s in enumerate(spec.train_subject_ids) if s == name]))
             for name in names}
    selected = []
    while len(selected) < count:
        for name in names:
            if pools[name] and len(selected) < count:
                selected.append(int(pools[name].pop()))
    source_stamp = _verified_archive_hash(spec.archive_path, spec.archive_sha256)
    batches = iter_train_batches(spec, batch_size=count, positions=selected,
                                 normalization=normalization, dtype=np.float32)
    try:
        batch = next(batches)
    finally:
        batches.close()
    _verify_bindings(spec.root, spec.input_sha256)
    _require(_stat_key(spec.archive_path) == source_stamp, 'Source archive changed during subset read')
    return batch


def _merge_moments(count, mean, m2, batch_count, batch_mean, batch_m2):
    if count == 0:
        return batch_count, batch_mean.copy(), batch_m2.copy()
    delta = batch_mean - mean
    total = count + batch_count
    return (total, mean + delta * (batch_count / total),
            m2 + batch_m2 + delta * delta * (count * batch_count / total))


def _safe_output(root, output_dir):
    root = Path(root).resolve()
    destination = Path(output_dir)
    if not destination.is_absolute():
        destination = root / destination
    expected = root / NORMALIZATION_RELATIVE
    _require(not destination.is_symlink(), 'Normalization output cannot be a symlink')
    destination = destination.resolve()
    _require(destination == expected.resolve() and destination.is_relative_to(root),
             f'Only the dedicated output directory is permitted: {expected}')
    return destination


def load_normalization(root, path):
    """Read an existing, fully committed and hash-bound normalization artifact.

    No data pass or source-array mapping occurs; source hash is checked when
    training rows are later read. Missing/partial/mismatched outputs are errors.
    """
    root = Path(root).resolve()
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    directory = path.parent if path.name == 'normalization.json' else path
    directory = _safe_output(root, directory)
    spec = load_generator_split(root)
    _require(directory.is_dir(), 'Normalization directory does not exist; manually fit stage 1 first')
    _require({p.name for p in directory.iterdir()} == {'normalization.json', 'manifest.json'},
             'Partial or unexpected normalization output; no automatic overwrite/recovery')
    manifest = json.loads((directory / 'manifest.json').read_bytes())
    _require(manifest.get('status') == 'complete' and manifest.get('schema_version') == 1 and
             manifest.get('input_sha256') == spec.input_sha256 and
             manifest.get('archive_sha256') == spec.archive_sha256 and
             manifest.get('code_sha256') == _code_binding(root),
             'Normalization manifest does not match current inputs or code')
    outputs = manifest.get('output_sha256', {})
    _require(set(outputs) == {'normalization.json'}, 'Unexpected normalization output binding')
    normalization = json.loads(_read_bound(directory / 'normalization.json', outputs['normalization.json']))
    _check_normalization(spec, normalization)
    return normalization


def fit_normalization(root, output_dir, chunk_size=32):
    """One float64 streaming pass over every inner TRAIN row; zero training.

    Population EEG moments pool all windows and time samples per electrode.
    XY moments pool windows per measured axis. Neither per-window nor
    per-subject normalization is applied. Reuse matching complete output;
    never overwrite or recompute it just because chunk_size changed.
    """
    root = Path(root).resolve()
    destination = _safe_output(root, output_dir)
    chunk_size = _integer(chunk_size, 'chunk_size', 1)
    if destination.exists():
        return load_normalization(root, destination)
    spec = load_generator_split(root)
    code_binding = _code_binding(root)
    source_stamp = _verified_archive_hash(spec.archive_path, spec.archive_sha256)
    eeg_count = xy_count = 0
    eeg_mean = np.zeros(128, dtype=np.float64)
    eeg_m2 = np.zeros(128, dtype=np.float64)
    xy_mean = np.zeros(2, dtype=np.float64)
    xy_m2 = np.zeros(2, dtype=np.float64)
    eeg_min, eeg_max = np.full(128, np.inf), np.full(128, -np.inf)
    xy_min, xy_max = np.full(2, np.inf), np.full(2, -np.inf)
    representative = None
    for batch in iter_train_batches(spec, batch_size=chunk_size, dtype=np.float64):
        eeg, xy = batch['eeg'], batch['xy']
        if representative is None:
            representative = (eeg[0].copy(), xy[0].copy())
        bm = eeg.mean(axis=(0, 2), dtype=np.float64)
        centered = eeg - bm[None, :, None]
        b2 = np.sum(centered * centered, axis=(0, 2), dtype=np.float64)
        eeg_count, eeg_mean, eeg_m2 = _merge_moments(
            eeg_count, eeg_mean, eeg_m2, len(eeg) * 500, bm, b2)
        ym = xy.mean(axis=0, dtype=np.float64)
        ycentered = xy - ym
        y2 = np.sum(ycentered * ycentered, axis=0, dtype=np.float64)
        xy_count, xy_mean, xy_m2 = _merge_moments(xy_count, xy_mean, xy_m2, len(xy), ym, y2)
        eeg_min = np.minimum(eeg_min, eeg.min(axis=(0, 2)))
        eeg_max = np.maximum(eeg_max, eeg.max(axis=(0, 2)))
        xy_min = np.minimum(xy_min, xy.min(axis=0))
        xy_max = np.maximum(xy_max, xy.max(axis=0))
    _require(eeg_count == 9656 * 500 and xy_count == 9656, 'Training statistics have incomplete coverage')
    eeg_std = np.sqrt(eeg_m2 / eeg_count)
    xy_std = np.sqrt(xy_m2 / xy_count)
    normalization = {
        'schema_version': 1, **_normalization_identity(spec),
        'population_ddof': 0, 'eeg_observations_per_channel': eeg_count,
        'xy_observations_per_axis': xy_count,
        'eeg_mean': eeg_mean.tolist(), 'eeg_std': eeg_std.tolist(),
        'xy_mean': xy_mean.tolist(), 'xy_std': xy_std.tolist(),
        'scale_floor_applied': False,
        'minimum_scale_rule': 'Fail if std <= float64 epsilon * max(1, abs(mean)); no clipping or floor',
        'eeg_transform': '(original_E1_to_E128 - global_train_channel_mean) / population_train_channel_std',
        'xy_transform': '(measured_continuous_xy_pixels - train_axis_mean) / population_train_axis_std',
        'inverse_transform': 'normalized_value * saved_std + saved_mean',
        'moment_algorithm': 'Float64 batch-centered sums with Chan parallel moment merging',
        'fit_chunk_size': chunk_size, 'signal_passes': 1,
        'normalization_scope': 'Global training-only; no per-window or per-subject fitting',
        'identity_interpretation': '20 published identity labels; not proof of 20 distinct biological persons',
        'heldout_signal_rows_read': 0, 'training_steps': 0,
    }
    _check_normalization(spec, normalization)
    for name, mean, scale, low, high, example in (
        ('eeg', eeg_mean[:, None], eeg_std[:, None], eeg_min[:, None], eeg_max[:, None], representative[0]),
        ('xy', xy_mean, xy_std, xy_min, xy_max, representative[1]),
    ):
        extrema = np.stack(((low - mean) / scale, (high - mean) / scale))
        _require(np.isfinite(extrema).all() and
                 np.max(np.abs(extrema)) <= np.finfo(np.float32).max,
                 f'{name} normalization cannot represent all training values in float32')
        restored = ((example - mean) / scale) * scale + mean
        _require(np.allclose(example, restored, rtol=1e-12, atol=1e-12),
                 f'{name} float64 affine round trip failed')
    normalization['checks'] = {
        'all_train_values_finite': True, 'all_scales_resolved_and_positive': True,
        'normalized_train_extrema_float32_representable': True,
        'representative_float64_roundtrip': True,
        'check_scope': 'Finiteness during the same TRAIN pass, global extrema, and one retained TRAIN example; no NN',
    }
    _verify_bindings(root, spec.input_sha256)
    _require(_code_binding(root) == code_binding, 'Normalization code changed during fitting')
    _require(_stat_key(spec.archive_path) == source_stamp, 'Source archive changed during fitting')
    payload = _json_bytes(normalization)
    manifest = {
        'schema_version': 1, 'status': 'complete', 'algorithm': ALGORITHM,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'archive_path': str(spec.archive_path), 'archive_sha256': spec.archive_sha256,
        'input_sha256': spec.input_sha256, 'code_sha256': code_binding,
        'output_sha256': {'normalization.json': hashlib.sha256(payload).hexdigest()},
        'software': {'python': sys.version, 'numpy': np.__version__},
        'source_hash_scope': 'Full archive bytes for identity only; only inner TRAIN signal/label rows decoded',
        'training_steps': 0, 'signal_passes': 1,
    }
    destination.mkdir(parents=True, exist_ok=False)
    # Exclusive writes; manifest is the last commit marker. A partial directory
    # deliberately remains an error on subsequent calls, never silently removed.
    with (destination / 'normalization.json').open('xb') as stream:
        stream.write(payload)
    with (destination / 'manifest.json').open('xb') as stream:
        stream.write(_json_bytes(manifest))
    return normalization
