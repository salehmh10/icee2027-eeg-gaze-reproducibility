"""Read-only inputs for the G8/ZUNA production-bank signal audit.

Preflight reads metadata and array headers only unless explicit hash verification
is requested. No generator, predictor, normalization or signal metrics run here.
The default real reference is generator inner TRAIN. Full estimator TRAIN is an
explicit option; it includes the generator's inner TEST and says so in its scope.
No interface exposes outer VALIDATION or outer TEST.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .c_generator_data import load_generator_split, _integer
from .development_data import CHANNEL_NAMES, _member_headers, _manifest_metadata, _stat_key, _verified_archive_hash
from .c_generator_training import _sha, _signature


CONDITIONS_SHA = '9f2e926c1efc5212fea38bb21aba0f770454589da53880cd97813e4ae2b977f6'
ASSIGNMENTS = 'artifacts/c_generator_split_v1/assignments.csv'
OUTER_MANIFEST = 'artifacts/a0_20261022/split_manifest.json'
BANKS = {
    'g8': dict(root='artifacts/c_generator_g8_production_v1/g8_memory_epoch_032_euler_100/best_flow',
               candidate='g8_memory_epoch_032_euler_100',
               checkpoint_sha256='6c9575cb9f93db53d1f802841d589be65e95aff5eaa4902154fb6e1fc4efd768',
               eeg_sha256='117c4410f1744fa37a922cb1bb4fad3bfb22c654c7598e00415c414c832cc852'),
    'zuna': dict(root='artifacts/c_zuna_production_v1/zuna_targeted_additional_epoch_002_euler_100/n13793',
                 candidate='zuna_targeted_additional_epoch_002_euler_100',
                 checkpoint_sha256='81d677950d41b8235b9abaf91838985bb093bb615f92d33480a9d61c7e23fbd9',
                 eeg_sha256='b44fb348ee3a39be63b98bc1364be193d67291ad11c4f8ae8b565635f6473037'),
}
_VERIFIED_FILES = {}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _relative(root, name):
    path = (root / name).resolve()
    _require(not Path(name).is_absolute() and path != root and path.is_relative_to(root), 'Unsafe input path')
    return path


def _read_bound(root, relative, digest):
    payload = _relative(root, relative).read_bytes()
    _require(hashlib.sha256(payload).hexdigest() == digest, f'Input metadata changed: {relative}')
    return payload


def _npy_header(path):
    """Read only a numeric NPY header, never mmap/decode its payload."""
    with Path(path).open('rb') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError('Unsupported NPY version')
        offset = stream.tell()
    _require(not fortran and not dtype.hasobject, 'Expected numeric C-order NPY')
    _require(Path(path).stat().st_size == offset + int(np.prod(shape)) * dtype.itemsize,
             'NPY payload size differs from header')
    return dict(shape=list(shape), dtype=dtype.str, offset=offset)


def _verified_file(path, expected):
    stamp = _stat_key(path)
    key = (stamp, expected)
    if key not in _VERIFIED_FILES:
        _require(_sha(path) == expected and _stat_key(path) == stamp, 'EEG file changed or checksum differs')
        _VERIFIED_FILES[key] = True
    return stamp


def _assignment_rows(root, digest):
    rows = list(csv.DictReader(io.StringIO(_read_bound(root, ASSIGNMENTS, digest).decode('utf-8'))))
    indexed = {int(row['sample_index']): row for row in rows}
    _require(len(indexed) == len(rows), 'Repeated assignment source index')
    points = sorted({(float(r['nominal_x']), float(r['nominal_y'])) for r in rows if r['nominal_x']})
    _require(len(points) == 25, 'Expected 25 nominal stimulus points')
    point_index = {point: i for i, point in enumerate(points)}
    for row in rows:
        _require(bool(row['nominal_x']) == bool(row['nominal_y']), 'Incomplete nominal coordinate')
        row['_stimulus_index'] = (-1 if not row['nominal_x'] else
                                  point_index[(float(row['nominal_x']), float(row['nominal_y']))])
    return indexed


def _metadata_lists(indices, assignments, subject_to_index, *, xy=None, stored_ids=None):
    chosen = [assignments[int(index)] for index in indices]
    result = dict(source_index=[int(i) for i in indices],
                  subject_id=[r['subject_id'] for r in chosen],
                  subject_index=[subject_to_index[r['subject_id']] for r in chosen],
                  stimulus_index=[int(r['_stimulus_index']) for r in chosen],
                  recording_id=[r['recording_id'] for r in chosen],
                  component_id=[r['component_id'] for r in chosen],
                  inner_split=[r['inner_split'] for r in chosen],
                  group_id=[r['group_id'] for r in chosen],
                  xy_pixels=None if xy is None else np.asarray(xy, dtype=np.float64).tolist())
    if stored_ids is not None:
        result['stored_label_id'] = [int(i) for i in stored_ids]
    return result


def _validate_conditions(conditions, train_indices, assignments, subject_to_index):
    required = {'bank_row', 'train_position', 'source_index', 'subject_index', 'subject_id',
                'stimulus_index', 'condition_occurrence', 'xy_pixels', 'xy_normalized'}
    _require(set(conditions) == required, 'Unexpected bank condition keys')
    count = len(conditions['source_index'])
    for key in required - {'xy_pixels', 'xy_normalized'}:
        _require(conditions[key].shape == (count,), f'Invalid condition shape: {key}')
    for key in required - {'xy_pixels', 'xy_normalized', 'subject_id'}:
        _require(conditions[key].dtype.kind in 'iu', f'Expected integer condition: {key}')
    p = conditions['train_position']
    _require(np.array_equal(conditions['bank_row'], np.arange(count)) and
             np.all((p >= 0) & (p < len(train_indices))), 'Invalid bank row/inner TRAIN position')
    _require(np.array_equal(conditions['source_index'], np.asarray(train_indices)[p]) and
             set(p.tolist()) == set(range(len(train_indices))), 'Bank conditions do not exactly cover inner TRAIN')
    names = np.array([assignments[int(i)]['subject_id'] for i in conditions['source_index']])
    cells = np.array([assignments[int(i)]['_stimulus_index'] for i in conditions['source_index']])
    _require(np.array_equal(names, conditions['subject_id']) and np.array_equal(cells, conditions['stimulus_index']) and
             np.array_equal([subject_to_index[s] for s in names], conditions['subject_index']), 'Condition identity/stimulus mapping differs')
    seen, occurrences = Counter(), []
    for position in p:
        occurrences.append(seen[int(position)])
        seen[int(position)] += 1
    _require(max(seen.values()) <= 2 and np.array_equal(occurrences, conditions['condition_occurrence']),
             'Condition occurrence plan differs')
    for key in ('xy_pixels', 'xy_normalized'):
        _require(conditions[key].shape == (count, 2) and np.isfinite(conditions[key]).all(), 'Invalid condition gaze')
    # Same source must carry exactly the same continuous coordinate on every draw.
    first = {}
    for i, source in enumerate(conditions['source_index']):
        first.setdefault(int(source), i)
        _require(np.array_equal(conditions['xy_pixels'][i], conditions['xy_pixels'][first[int(source)]]),
                 'Repeated source condition changed gaze')


def _bank(root, name, evidence):
    frozen = BANKS[name]
    base = frozen['root']
    documents = {}
    for filename in ('manifest.json', 'summary.json', 'dataset.json', 'conditions.json', 'bank/bank.json', 'bank/result.json'):
        relative = f'{base}/{filename}'
        payload = _relative(root, relative).read_bytes()
        evidence[relative] = hashlib.sha256(payload).hexdigest()
        documents[filename] = json.loads(payload)
    manifest, summary, dataset = [documents[k] for k in ('manifest.json', 'summary.json', 'dataset.json')]
    schema, result = documents['bank/bank.json'], documents['bank/result.json']
    signature = manifest['signature']
    _require(signature == _signature(manifest['contract']) == summary['signature'] == dataset['signature'],
             'Production manifest signatures differ')
    _require(summary['status'] == result['status'] == 'completed', 'Production bank is incomplete')
    _require(result['identity'] == schema['identity'] and result['identity']['signature'] == signature and
             result['identity']['candidate'] == frozen['candidate'] and
             result['identity']['checkpoint_sha256'] == frozen['checkpoint_sha256'] and
             result['identity']['conditions_sha256'] == CONDITIONS_SHA, 'Production model identity differs')
    _require(result['eeg_sha256'] == frozen['eeg_sha256'] and
             result['shape'] == schema['shape'] == [13793, 128, 500] and result['dtype'] == schema['dtype'] == 'float32' and
             result['units'] == schema['units'] == dataset['eeg_units'] == 'original_archive_eeg_units' and
             schema['axis_order'] == ['sample', 'channel', 'time'], 'Production signal schema differs')
    _require(dataset['channel_names'] == list(CHANNEL_NAMES) and dataset['omitted_channel'] == 'Cz' and
             dataset['sampling_hz'] == dataset['time_samples'] == 500 and dataset['gaze_units'] == 'pixels' and
             dataset['samples_per_model'] == 13793 and dataset['unique_training_conditions'] == 9656 and
             dataset['repeated_conditions'] == 4137 and dataset['conditions_sha256'] == CONDITIONS_SHA,
             'Production channel/unit/condition budget differs')
    _require(documents['conditions.json']['sha256'] == CONDITIONS_SHA, 'Condition sidecar differs')
    condition_path = f'{base}/conditions.npz'
    payload = _read_bound(root, condition_path, CONDITIONS_SHA)
    evidence[condition_path] = CONDITIONS_SHA
    with np.load(io.BytesIO(payload), allow_pickle=False) as source:
        conditions = {k: source[k].copy() for k in source.files}
    eeg_path = f'{base}/bank/eeg.npy'
    header = _npy_header(_relative(root, eeg_path))
    _require(header['shape'] == [13793, 128, 500] and np.dtype(header['dtype']) == np.dtype('float32'),
             'Production EEG header differs')
    return dict(kind='synthetic', count=13793, eeg_path=eeg_path, eeg_sha256=frozen['eeg_sha256'],
                conditions_path=condition_path, conditions_sha256=CONDITIONS_SHA,
                checkpoint_sha256=frozen['checkpoint_sha256'], candidate=frozen['candidate'],
                evidence_hash=evidence[f'{base}/bank/result.json'], header=header), conditions, dataset


def preflight(root, include_full_estimator_train=False, verify_eeg_hashes=False):
    """Metadata/header-only check by default; no input or output is modified."""
    _require(type(include_full_estimator_train) is bool and type(verify_eeg_hashes) is bool, 'Flags must be Boolean')
    root = Path(root).resolve()
    spec = load_generator_split(root)
    _require(len(spec.train_indices) == 9656, 'Unexpected generator TRAIN count')
    evidence = dict(spec.input_sha256)
    assignments = _assignment_rows(root, evidence[ASSIGNMENTS])
    _require(len(assignments) == 13793 and Counter(r['inner_split'] for r in assignments.values()) ==
             {'train': 9656, 'validation': 2051, 'test': 2086}, 'Unexpected frozen TRAIN partition')
    descriptors = _member_headers(spec.archive_path)
    _require(tuple(descriptors['EEG.npy']['shape']) == spec.archive_shape, 'Source archive header differs')
    datasets, previous = {}, None
    for name in ('g8', 'zuna'):
        entry, conditions, dataset = _bank(root, name, evidence)
        _require(dataset['subject_to_index'] == spec.subject_to_index, 'Bank subject index map differs')
        _validate_conditions(conditions, spec.train_indices, assignments, spec.subject_to_index)
        if previous is not None:
            _require(all(np.array_equal(previous[k], conditions[k]) for k in previous), 'G8 and ZUNA conditions differ')
        entry['metadata'] = _metadata_lists(conditions['source_index'], assignments, spec.subject_to_index,
                                            xy=conditions['xy_pixels'])
        entry['metadata']['condition_occurrence'] = conditions['condition_occurrence'].tolist()
        entry['metadata']['train_position'] = conditions['train_position'].tolist()
        datasets[name], previous = entry, conditions
    by_source = {int(source): xy for source, xy in zip(previous['source_index'], previous['xy_pixels'])}
    real = dict(kind='real', count=9656, eeg_path=str(spec.archive_path), eeg_sha256=spec.archive_sha256,
                archive_descriptors=descriptors, conditions_path=datasets['g8']['conditions_path'],
                evidence_hash=evidence[ASSIGNMENTS], scope='generator_inner_train',
                metadata=_metadata_lists(spec.train_indices, assignments, spec.subject_to_index,
                    xy=[by_source[int(i)] for i in spec.train_indices], stored_ids=spec.stored_label_ids))
    datasets['real_train'] = real
    if include_full_estimator_train:
        _, outer = _manifest_metadata(_read_bound(root, OUTER_MANIFEST, evidence[OUTER_MANIFEST]))
        retained = {int(row['sample_index']): row for row in outer if row['split'] == 'train' and row['status'] == 'retained'}
        indices = sorted(assignments)
        _require(set(indices) == set(retained), 'Full estimator view differs from frozen outer TRAIN')
        datasets['real_estimator_train'] = dict(kind='real', count=13793, eeg_path=str(spec.archive_path),
            eeg_sha256=spec.archive_sha256, archive_descriptors=descriptors, conditions_path=None,
            evidence_hash=evidence[ASSIGNMENTS], scope='outer_train_including_generator_inner_test',
            metadata=_metadata_lists(indices, assignments, spec.subject_to_index,
                stored_ids=[retained[i]['stored_label_id'] for i in indices]))
    if verify_eeg_hashes:
        _verified_archive_hash(spec.archive_path, spec.archive_sha256)
        for name in ('g8', 'zuna'):
            _verified_file(_relative(root, datasets[name]['eeg_path']), datasets[name]['eeg_sha256'])
    contract = dict(schema_version=1, dataset_order=['real_train', 'g8', 'zuna'] +
                    (['real_estimator_train'] if include_full_estimator_train else []), datasets=datasets,
                    evidence_sha256=evidence, subject_to_index=spec.subject_to_index,
                    include_full_estimator_train=include_full_estimator_train,
                    access_policy=dict(outer_validation=False, outer_test=False,
                        generator_inner_test=include_full_estimator_train,
                        generator_inner_test_count=2086 if include_full_estimator_train else 0,
                        preflight_decoded_eeg_rows=0, preflight_decoded_archive_target_rows=0),
                    eeg_hashes_verified=verify_eeg_hashes,
                    source_units='original_archive_eeg_units', sampling_hz=500, channels=list(CHANNEL_NAMES))
    contract['signature'] = _signature(contract)
    return contract


def _entry(root, contract, name):
    _require(name in ('real_train', 'g8', 'zuna', 'real_estimator_train'), 'Unsupported dataset; outer held-out access is prohibited')
    _require(contract.get('signature') == _signature({k: v for k, v in contract.items() if k != 'signature'}),
             'Input contract changed')
    _require(name in contract['datasets'] and (name != 'real_estimator_train' or
             contract.get('include_full_estimator_train') is True), 'Full estimator TRAIN was not explicitly enabled')
    entry = contract['datasets'][name]
    assignments = _assignment_rows(root, contract['evidence_sha256'][ASSIGNMENTS])
    source = entry['metadata']['source_index']
    _require(len(source) == entry['count'] and all(i in assignments for i in source), 'Input contains a source outside outer TRAIN')
    if name != 'real_estimator_train':
        _require(all(assignments[i]['inner_split'] == 'train' for i in source), 'Default input escaped generator inner TRAIN')
    expected = sorted(assignments) if name == 'real_estimator_train' else sorted(i for i, r in assignments.items() if r['inner_split'] == 'train')
    if entry['kind'] == 'real':
        _require(source == expected, 'Real source indices differ from the authorized role')
    for i, subject, stimulus in zip(source, entry['metadata']['subject_id'], entry['metadata']['stimulus_index']):
        _require(assignments[i]['subject_id'] == subject and assignments[i]['_stimulus_index'] == stimulus,
                 'Dataset row metadata differs from frozen assignments')
    return entry


def metadata(root, contract, name):
    """Return copied metadata arrays; optional full real XY is read in batches only."""
    entry = _entry(Path(root).resolve(), contract, name)
    return {k: None if v is None else np.asarray(v).copy() for k, v in entry['metadata'].items()}


def batches(root, contract, name, start, end, batch_size):
    """Yield bounded (original-unit EEG, aligned metadata); close if stopping early."""
    root = Path(root).resolve()
    entry = _entry(root, contract, name)
    start, end, batch_size = [_integer(v, label, minimum) for v, label, minimum in
                              ((start, 'start', 0), (end, 'end', 0), (batch_size, 'batch_size', 1))]
    _require(start < end <= entry['count'], 'Requested batch interval is outside the dataset')
    values = {k: None if v is None else np.asarray(v) for k, v in entry['metadata'].items()}
    eeg_map = labels_map = None
    try:
        if entry['kind'] == 'synthetic':
            path = _relative(root, entry['eeg_path'])
            stamp = _verified_file(path, entry['eeg_sha256'])
            _require(_npy_header(path) == entry['header'], 'Synthetic EEG header changed')
            _read_bound(root, entry['conditions_path'], entry['conditions_sha256'])
            eeg_map = np.load(path, mmap_mode='r', allow_pickle=False)
        else:
            path = Path(entry['eeg_path']).resolve()
            stamp = _verified_archive_hash(path, entry['eeg_sha256'])
            descriptors = _member_headers(path)
            # JSON serialization changes tuple shapes to lists; normalize before comparison.
            _require(json.loads(json.dumps(descriptors)) == json.loads(json.dumps(entry['archive_descriptors'])), 'Archive headers changed')
            eeg_map = np.memmap(path, mode='r', **descriptors['EEG.npy'])
            labels_map = np.memmap(path, mode='r', **descriptors['labels.npy'])
        for first in range(start, end, batch_size):
            last = min(first + batch_size, end)
            _require(_stat_key(path) == stamp, 'Input EEG changed during reading')
            part = {k: None if v is None else v[first:last].copy() for k, v in values.items()}
            if entry['kind'] == 'synthetic':
                eeg = np.array(eeg_map[first:last], dtype=np.float32, order='C', copy=True)
            else:
                source = part['source_index'].astype(np.int64)
                labels = np.array(labels_map[source], copy=True)
                _require(np.array_equal(labels[:, 0], part['stored_label_id']), 'Authorized real row stored identity differs')
                xy = np.asarray(labels[:, 1:3], dtype=np.float64)
                if part['xy_pixels'] is not None:
                    _require(np.array_equal(xy, part['xy_pixels']), 'Real gaze differs from the production condition')
                part['xy_pixels'] = xy.copy()
                eeg = np.array(eeg_map[source, :, :128].transpose(0, 2, 1), dtype=np.float64, order='C', copy=True)
            _require(eeg.shape == (last-first, 128, 500) and np.isfinite(eeg).all() and
                     np.isfinite(part['xy_pixels']).all(), 'Nonfinite or malformed input batch')
            _require(_stat_key(path) == stamp, 'Input EEG changed during reading')
            yield eeg, part
    finally:
        for array in (eeg_map, labels_map):
            if array is not None:
                array._mmap.close()
