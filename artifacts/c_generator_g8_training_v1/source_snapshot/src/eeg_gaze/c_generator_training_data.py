"""Bounded access to frozen generator TRAIN and VALIDATION, never TEST.

The normalization fitted on inner TRAIN is reused unchanged. Assignment and A0
metadata are checked before opening read-only source mappings. Opening a map
does not decode a row; only a role view's checked logical positions are read.
Whole-file source hashing reads opaque bytes and is cached within the process.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import io
from pathlib import Path

import numpy as np

from .c_generator_data import (
    EXPECTED_COUNTS, NORMALIZATION_RELATIVE, SPLIT_RELATIVE,
    _integer, _read_bound, _require, _verify_bindings,
    load_generator_split, load_normalization,
)
from .development_data import (
    _manifest_metadata, _member_headers, _stat_key, _verified_archive_hash,
)


def _readonly_int64(values):
    array = np.array(values, dtype=np.int64, copy=True)
    _require(array.ndim == 1, 'Expected one-dimensional role metadata')
    array.flags.writeable = False
    return array


@dataclass(frozen=True)
class _RoleMetadata:
    role: str
    source_indices: np.ndarray
    subject_ids: tuple[str, ...]
    stored_label_ids: tuple[int, ...]
    stimulus_indices: np.ndarray


def _load_role_metadata(spec):
    """Read only identity/split/stimulus metadata; source_match/XY are skipped."""
    a0_relative = 'artifacts/a0_20261022/split_manifest.json'
    policy, original_rows = _manifest_metadata(_read_bound(
        spec.root / a0_relative, spec.input_sha256[a0_relative]))
    outer_train = {int(row['sample_index']): row for row in original_rows
                   if row['split'] == 'train' and row['status'] == 'retained'}
    relative = f'{SPLIT_RELATIVE}/assignments.csv'
    payload = _read_bound(spec.root / relative, spec.input_sha256[relative])
    assignments = list(csv.DictReader(io.StringIO(payload.decode('utf-8'))))
    nominal = []
    for row in assignments:
        x, y = row['nominal_x'].strip(), row['nominal_y'].strip()
        _require(bool(x) == bool(y), 'Incomplete nominal gaze metadata')
        point = (float(x), float(y)) if x else None
        _require(point is None or np.isfinite(point).all(), 'Nonfinite nominal gaze metadata')
        nominal.append(point)
    stimulus_coordinates = tuple(sorted({point for point in nominal if point is not None}))
    _require(len(stimulus_coordinates) == 25, 'Expected 25 nominal gaze positions')
    point_to_index = {point: index for index, point in enumerate(stimulus_coordinates)}
    selected = {'train': [], 'validation': []}
    for row, point in zip(assignments, nominal):
        if row['inner_split'] not in selected:
            continue  # The existing frozen split verifier checks TEST metadata.
        index = int(row['sample_index'])
        _require(index in outer_train, 'C development row is outside outer TRAIN')
        original = outer_train[index]
        subject = row['subject_id']
        _require(original['subject_id'] == subject and
                 original['candidate_subject_ids'] == [subject] and
                 row['component_id'] == original['component_id'] and
                 policy['subject_to_split'].get(subject) == 'train' and
                 policy['component_to_split'].get(original['component_id']) == 'train' and
                 subject in spec.subject_to_index,
                 'C development identity does not match frozen outer TRAIN')
        selected[row['inner_split']].append((index, subject,
            _integer(original['stored_label_id'], 'stored label ID'),
            -1 if point is None else point_to_index[point]))
    result = {}
    for role, rows in selected.items():
        _require(len(rows) == EXPECTED_COUNTS[role], f'Unexpected {role} row count')
        indices = _readonly_int64([row[0] for row in rows])
        _require(np.all(indices[1:] > indices[:-1]), f'{role} indices are not strictly sorted')
        subjects = tuple(row[1] for row in rows)
        _require(set(subjects) == set(spec.subject_to_index), f'{role} identity coverage changed')
        result[role] = _RoleMetadata(role, indices, subjects,
            tuple(row[2] for row in rows), _readonly_int64([row[3] for row in rows]))
    _require(np.array_equal(result['train'].source_indices, spec.train_indices),
             'Full training access differs from the normalization training set')
    _require(result['train'].subject_ids == spec.train_subject_ids and
             result['train'].stored_label_ids == spec.stored_label_ids,
             'Training identity metadata differs from the frozen split')
    _require(not np.intersect1d(result['train'].source_indices,
                               result['validation'].source_indices).size,
             'Inner TRAIN and VALIDATION overlap')
    return result, stimulus_coordinates


class _RoleView:
    def __init__(self, owner, metadata):
        _require(metadata.role in ('train', 'validation'),
                 'Generator views permit only inner train or validation')
        self._owner = owner
        self.role = metadata.role
        self._source_indices = _readonly_int64(metadata.source_indices)
        self.subject_ids = tuple(metadata.subject_ids)
        self._stored_label_ids = tuple(metadata.stored_label_ids)
        self._stimulus_indices = _readonly_int64(metadata.stimulus_indices)
        self._subject_indices = _readonly_int64(
            [owner.spec.subject_to_index[subject] for subject in self.subject_ids])
        _require(len(self.subject_ids) == len(self._stored_label_ids) ==
                 len(self._stimulus_indices) == len(self._source_indices),
                 'Role metadata lengths disagree')
        _require(len(self) > 0 and np.all(self._source_indices >= 0) and
                 np.all(self._source_indices < owner.spec.archive_shape[0]) and
                 len(np.unique(self._source_indices)) == len(self),
                 'Role contains duplicate or out-of-range source indices')

    def __len__(self):
        return len(self._source_indices)

    @property
    def source_indices(self):
        return self._source_indices.view()

    @property
    def subject_indices(self):
        return self._subject_indices.view()

    @property
    def stimulus_indices(self):
        """Nominal cell 0..24; -1 denotes a stimulus-off window."""
        return self._stimulus_indices.view()

    def get_batch(self, positions):
        """Fetch unique logical positions in this role, with TRAIN normalization."""
        checked = [_integer(position, f'inner {self.role} position') for position in positions]
        _require(checked and max(checked) < len(self), f'Inner {self.role} position out of range')
        _require(len(set(checked)) == len(checked), 'Duplicate logical positions are not permitted')
        chosen = np.asarray(checked, dtype=np.int64)
        self._owner._check_open()
        indices = self._source_indices[chosen]
        eeg = np.empty((len(chosen), 128, 500), dtype=np.float64)
        xy = np.empty((len(chosen), 2), dtype=np.float64)
        for output, (position, source) in enumerate(zip(chosen, indices)):
            label = self._owner._labels_map[int(source)]
            _require(label[0] == self._stored_label_ids[int(position)],
                     f'Stored identity differs at authorized {self.role} row {source}')
            eeg[output] = self._owner._eeg_map[int(source), :, :128].T
            xy[output] = label[1:3]
        _require(np.isfinite(eeg).all() and np.isfinite(xy).all(),
                 f'Nonfinite EEG or measured gaze in inner {self.role}')
        eeg -= self._owner._eeg_mean[None, :, None]
        eeg /= self._owner._eeg_std[None, :, None]
        xy -= self._owner._xy_mean
        xy /= self._owner._xy_std
        eeg = np.asarray(eeg, dtype=np.float32, order='C')
        xy = np.asarray(xy, dtype=np.float32, order='C')
        _require(np.isfinite(eeg).all() and np.isfinite(xy).all(),
                 f'Transformed {self.role} values overflow')
        self._owner._check_open()
        return {'eeg': eeg, 'xy': xy, 'subject_index': self._subject_indices[chosen].copy(),
                'source_index': indices.copy(), 'position': chosen.copy()}


class GeneratorTrainingData:
    """Shared read-only source maps and separate TRAIN/VALIDATION role views."""
    def __init__(self, spec, normalization, roles, stimulus_coordinates):
        self.spec = spec
        self.normalization = normalization
        self.stimulus_coordinates = tuple(stimulus_coordinates)
        self._eeg_map = self._labels_map = None
        self._closed = True
        self._eeg_mean = np.asarray(normalization['eeg_mean'], dtype=np.float64).copy()
        self._eeg_std = np.asarray(normalization['eeg_std'], dtype=np.float64).copy()
        self._xy_mean = np.asarray(normalization['xy_mean'], dtype=np.float64).copy()
        self._xy_std = np.asarray(normalization['xy_std'], dtype=np.float64).copy()
        self.train = _RoleView(self, roles['train'])
        self.validation = _RoleView(self, roles['validation'])
        _require(not np.intersect1d(self.train.source_indices, self.validation.source_indices).size,
                 'Inner TRAIN and VALIDATION overlap')
        self._stamp = _verified_archive_hash(spec.archive_path, spec.archive_sha256)
        descriptors = _member_headers(spec.archive_path)
        _require(tuple(descriptors['EEG.npy']['shape']) == spec.archive_shape and
                 _stat_key(spec.archive_path) == self._stamp, 'Source schema or identity changed')
        try:
            self._eeg_map = np.memmap(spec.archive_path, mode='r', **descriptors['EEG.npy'])
            self._labels_map = np.memmap(spec.archive_path, mode='r', **descriptors['labels.npy'])
            self._closed = False
            self._check_open()
        except BaseException:
            self.close()
            raise

    def _check_open(self):
        _require(not self._closed, 'Generator training data is closed')
        _require(_stat_key(self.spec.archive_path) == self._stamp,
                 'Source archive changed during generator training access')

    def choose_quality_positions(self, count=100, seed=20261104):
        """Outcome-blind validation panel, balanced over identities and gaze cells.

        Default: 5 different nominal cells per identity and 4 windows per cell
        across the 20 identities. Stimulus-off rows are excluded from this small
        panel, but remain in full validation. Each selected cell contributes one
        seeded random row, without inspecting EEG or measured gaze.
        """
        count = _integer(count, 'quality panel count', 1)
        seed = _integer(seed, 'quality panel seed')
        view = self.validation
        subjects = list(range(len(self.spec.subject_to_index)))
        points = list(range(len(self.stimulus_coordinates)))
        _require(subjects and points and count <= len(subjects) * len(points),
                 'Quality count must not exceed one row per identity/nominal-cell pair')
        rng = np.random.default_rng(seed)
        rng.shuffle(subjects)
        rng.shuffle(points)
        base, remainder = divmod(count, len(subjects))
        selected, cursor = [], 0
        for rank, subject in enumerate(subjects):
            quota = base + (rank < remainder)
            for _ in range(quota):
                point = points[cursor % len(points)]
                candidates = np.flatnonzero((view._subject_indices == subject) &
                                             (view._stimulus_indices == point))
                _require(len(candidates) > 0, 'Validation identity/nominal-cell coverage is incomplete')
                selected.append(int(rng.choice(candidates)))
                cursor += 1
        result = _readonly_int64(selected)
        _require(len(np.unique(result)) == count, 'Quality panel unexpectedly repeats a row')
        return result

    def close(self):
        for name in ('_eeg_map', '_labels_map'):
            array = getattr(self, name, None)
            if array is not None:
                array._mmap.close()
                setattr(self, name, None)
        self._closed = True

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def open_training_data(root):
    """Verify frozen inputs and existing normalization, then open role-safe maps."""
    root = Path(root).resolve()
    spec = load_generator_split(root)
    normalization = load_normalization(root, root / NORMALIZATION_RELATIVE)
    roles, coordinates = _load_role_metadata(spec)
    _verify_bindings(root, spec.input_sha256)
    return GeneratorTrainingData(spec, normalization, roles, coordinates)
