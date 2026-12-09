"""Frozen A0 train/validation access, with no development access to test targets.

Only numeric NPY headers are decoded when opening the source NPZ. Both members
are mapped read-only, and an item fetch reads only the selected development row.
Whole-file SHA256 necessarily reads all archive bytes for identity verification;
this does not decode or expose held-out EEG or target arrays. Manifest source
matches (which contain XY targets) are skipped without JSON value decoding.
"""
from __future__ import annotations

import hashlib
import json
import math
import operator
import os
from pathlib import Path
import struct
import threading
import zipfile

import numpy as np

from .data.io import sha256_file

PROTOCOL_ID = 'eegvit_subject_disjoint_identity_only_v2'
CHANNEL_NAMES = tuple(f'E{i}' for i in range(1, 129))
_HASH_CACHE = {}
_HASH_LOCK = threading.Lock()
_REQUIRED_PROOFS = {'split_manifest.json', 'split_indices.npz', 'sample_source_mapping.json',
                    'source_records.json', 'source_identity_evidence.json',
                    'deduplication_certificate.json', 'overlap_window_edges.npz', 'overlap_summary.json'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _stat_key(path):
    value = path.stat()
    return (os.getpid(), str(path), value.st_dev, value.st_ino,
            value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _verified_archive_hash(path, expected):
    """Cache a full digest only within this process and while file stat agrees."""
    before = _stat_key(path)
    with _HASH_LOCK:
        digest = _HASH_CACHE.get(before)
        if digest is None:
            digest = sha256_file(path)
            _require(_stat_key(path) == before, 'Source archive changed while hashing')
            _HASH_CACHE[before] = digest
    _require(digest == expected, 'Source archive SHA256 differs from the validated archive')
    return before


def _space(text, position):
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def _value_end(text, position):
    """Find a JSON token's end lexically; do not decode its contents."""
    position = _space(text, position)
    start = position
    if position >= len(text):
        raise ValueError('Truncated JSON metadata')
    if text[position] == '"':
        position += 1
        while position < len(text):
            if text[position] == '\\':
                position += 2
            elif text[position] == '"':
                return position+1
            else:
                position += 1
        raise ValueError('Unterminated JSON string')
    if text[position] in '[{':
        stack = []
        while position < len(text):
            char = text[position]
            if char == '"':
                position = _value_end(text, position)
                continue
            if char in '[{':
                stack.append(char)
            elif char in ']}':
                _require(stack and stack.pop() == ('[' if char == ']' else '{'), 'Invalid JSON nesting')
                if not stack:
                    return position+1
            position += 1
        raise ValueError('Unterminated JSON container')
    while position < len(text) and text[position] not in ',}]' and not text[position].isspace():
        position += 1
    _require(position > start, 'Invalid JSON metadata token')
    return position


def _object_fields(text, start=0):
    position = _space(text, start)
    _require(text[position] == '{', 'Expected a JSON metadata object')
    position += 1
    seen = set()
    while True:
        position = _space(text, position)
        if text[position] == '}':
            return
        end = _value_end(text, position)
        key = json.loads(text[position:end])
        _require(isinstance(key, str) and key not in seen, 'Invalid or repeated metadata key')
        seen.add(key)
        position = _space(text, end)
        _require(text[position] == ':', 'Missing metadata colon')
        start_value = _space(text, position+1)
        end_value = _value_end(text, start_value)
        yield key, start_value, end_value
        position = _space(text, end_value)
        _require(text[position] in ',}', 'Invalid metadata field separator')
        if text[position] == '}':
            return
        position += 1


def _manifest_metadata(payload):
    """Decode policy and non-target row metadata, never source_match or XY."""
    text = payload.decode('utf-8-sig')
    allowed = {'sample_index', 'stored_label_id', 'status', 'subject_id',
               'candidate_subject_ids', 'component_id', 'split'}
    policy, rows = None, None
    for key, start, end in _object_fields(text):
        if key == 'policy':
            policy = json.loads(text[start:end])
        elif key == 'samples':
            _require(text[start] == '[', 'Expected metadata sample array')
            rows = []
            position = _space(text, start+1)
            while text[position] != ']':
                row_end = _value_end(text, position)
                row = {name: json.loads(text[left:right])
                       for name, left, right in _object_fields(text, position) if name in allowed}
                rows.append(row)
                position = _space(text, row_end)
                _require(text[position] in ',]', 'Invalid metadata sample separator')
                if text[position] == ',':
                    position = _space(text, position+1)
    _require(isinstance(policy, dict) and isinstance(rows, list), 'Missing manifest policy or samples')
    return policy, rows


def _member_headers(path):
    """Read ZIP/NPY headers only; np.load/open_npz are deliberately not used."""
    descriptors = {}
    with zipfile.ZipFile(path) as archive, path.open('rb') as stream:
        _require(len(archive.namelist()) == 2 and set(archive.namelist()) == {'EEG.npy', 'labels.npy'},
                 'Unexpected source NPZ members')
        for name in ('EEG.npy', 'labels.npy'):
            info = archive.getinfo(name)
            _require(info.compress_type == zipfile.ZIP_STORED and not info.flag_bits & 1,
                     'Source NPY members must be unencrypted and stored')
            stream.seek(info.header_offset)
            local = stream.read(30)
            _require(len(local) == 30 and local[:4] == b'PK\x03\x04', 'Invalid ZIP local header')
            name_length, extra_length = struct.unpack_from('<HH', local, 26)
            member_start = info.header_offset+30+name_length+extra_length
            stream.seek(member_start)
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError('Unsupported source NPY version')
            _require(not fortran and dtype.str == '<f8' and not dtype.hasobject,
                     'Expected C-order little-endian float64 source arrays')
            offset = stream.tell()
            _require(offset-member_start+math.prod(shape)*dtype.itemsize == info.file_size,
                     'Source NPY member size mismatch')
            descriptors[name] = {'offset': offset, 'dtype': dtype.str, 'shape': shape}
    shape = descriptors['EEG.npy']['shape']
    _require(len(shape) == 3 and shape[1:] == (500, 129), 'Expected source EEG shape N x 500 x 129')
    _require(descriptors['labels.npy']['shape'] == (shape[0], 3), 'Unexpected source label shape')
    return descriptors


class DevelopmentDataset:
    """NumPy dataset: item -> (128 x 500 float32 EEG, 2 float32 XY).

    Returned arrays are independent copies; callers can transform them without
    altering the archive. No normalization or coordinate centering is applied.
    Windows workers reopen read-only maps and recheck the archive hash locally.
    """
    channel_names = CHANNEL_NAMES
    omitted_channel = 'Cz'
    channel_count = 128
    time_samples = 500
    sampling_rate_hz = 500
    protocol_id = PROTOCOL_ID

    def __init__(self, archive, split, indices, subjects, stored_ids, descriptors, archive_sha, stat_key):
        self._archive = archive
        self.split = split
        self._indices = np.array(indices, dtype=np.int64, copy=True)
        self._indices.flags.writeable = False
        self.subject_ids = tuple(subjects)
        self._stored_ids = tuple(stored_ids)
        self._descriptors = descriptors
        self.archive_sha256 = archive_sha
        self._stat = stat_key
        self._eeg = self._labels = None
        self._map_pid = None

    def __len__(self):
        return len(self._indices)

    def _position(self, index):
        if isinstance(index, (bool, np.bool_)):
            raise TypeError('Dataset index must be an integer, not Boolean')
        position = operator.index(index)
        if not 0 <= position < len(self):
            raise IndexError('Development dataset index out of range')
        return position

    def source_index(self, index):
        return int(self._indices[self._position(index)])

    def subject_id(self, index):
        return self.subject_ids[self._position(index)]

    @property
    def indices(self):
        result = self._indices.copy()
        result.flags.writeable = False
        return result

    def _ensure_maps(self):
        if self._map_pid != os.getpid():
            self._stat = _verified_archive_hash(self._archive, self.archive_sha256)
            self._eeg = np.memmap(self._archive, mode='r', **self._descriptors['EEG.npy'])
            self._labels = np.memmap(self._archive, mode='r', **self._descriptors['labels.npy'])
            self._map_pid = os.getpid()
        _require(_stat_key(self._archive) == self._stat, 'Source archive changed after development data were loaded')

    def __getitem__(self, index):
        position = self._position(index)
        self._ensure_maps()
        source = int(self._indices[position])
        # Only this authorized development row is indexed, including its label ID.
        label_row = self._labels[source]
        _require(label_row[0] == self._stored_ids[position], 'Selected row label ID differs from its manifest')
        eeg = np.array(self._eeg[source, :, :128].T, dtype=np.float32, order='C', copy=True)
        xy = np.array(label_row[1:3], dtype=np.float32, copy=True)
        _require(np.isfinite(eeg).all() and np.isfinite(xy).all(), 'Nonfinite development sample or target')
        return eeg, xy

    def target_xy(self, index, *, dtype=np.float32):
        """Read only this development row's target; float64 supports exact baselines."""
        position = self._position(index)
        dtype = np.dtype(dtype)
        _require(dtype in (np.dtype('float32'), np.dtype('float64')), 'Target dtype must be float32 or float64')
        self._ensure_maps()
        row = self._labels[int(self._indices[position])]
        _require(row[0] == self._stored_ids[position], 'Selected row label ID differs from its manifest')
        target = np.array(row[1:3], dtype=dtype, copy=True)
        _require(np.isfinite(target).all(), 'Nonfinite development target')
        return target

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_eeg'] = state['_labels'] = state['_map_pid'] = None
        return state

    def close(self):
        for array in (self._eeg, self._labels):
            if array is not None:
                array._mmap.close()
        self._eeg = self._labels = self._map_pid = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def load_development_split(archive: Path, artifacts_dir: Path, split: str, channel_count=128):
    """Load only a frozen train/validation view; reject all other split names first."""
    if split not in ('train', 'validation'):
        raise ValueError('Development access permits only train or validation; test is sealed')
    if isinstance(channel_count, (bool, np.bool_)) or operator.index(channel_count) != 128:
        raise ValueError('The paper development contract requires exactly 128 channels E1..E128')
    archive, directory = Path(archive).resolve(), Path(artifacts_dir).resolve()
    validation = json.loads((directory/'validation.json').read_bytes())
    _require(validation.get('status') == 'passed' and validation.get('accepted_for_training') is True
             and validation.get('require_unambiguous_subject_identity') is True,
             'A passed strict-identity validation is required')
    _require(validation.get('source_check', {}).get('source_values_verified') is True,
             'Source values were not independently verified')
    bound = validation['input_artifact_sha256']
    _require(_REQUIRED_PROOFS <= bound.keys(), 'Validation omits required artifact bindings')
    for name, expected in bound.items():
        _require(Path(name).name == name, 'Unsafe artifact binding path')
        _require(sha256_file(directory/name) == expected, f'Validated artifact hash changed: {name}')
    payload = (directory/'split_manifest.json').read_bytes()
    _require(hashlib.sha256(payload).hexdigest() == bound['split_manifest.json'], 'Manifest changed while loading')
    policy, rows = _manifest_metadata(payload)
    _require(policy.get('protocol_id') == PROTOCOL_ID
             and policy.get('require_unambiguous_subject_identity') is True,
             'Only strict identity protocol v2 is supported')
    _require(policy.get('exact_split_status') == validation.get('exact_split_status') == 'unverified',
             'Unsupported exact-paper-split claim')
    _require(policy.get('archive_sha256') == validation['archive_sha256'], 'Archive bindings disagree')
    for name, expected in policy['input_artifact_sha256'].items():
        _require(bound.get(name) == expected, f'Policy and validator artifact bindings disagree: {name}')
    audit_dir = Path(__file__).resolve().parent/'data'
    _require(sha256_file(audit_dir/'split_validation.py') == validation['validator_code_sha256'],
             'Independent validator code changed since validation')
    for name, expected in validation['builder_code_sha256'].items():
        _require(name in ('clean_split.py', 'deduplicate.py') and sha256_file(audit_dir/name) == expected,
                 f'Split construction code changed since validation: {name}')
    _require(validation['builder_code_sha256'].get('clean_split.py') == policy.get('code_sha256')
             and validation['builder_code_sha256'].get('deduplicate.py') == policy.get('deduplication_code_sha256'),
             'Manifest and validation code bindings disagree')
    index_path = directory/'split_indices.npz'
    with np.load(index_path, allow_pickle=False) as stored:
        _require(set(stored.files) == {'train', 'validation', 'test', 'excluded'}, 'Unexpected index members')
        indices = stored[split]
    _require(sha256_file(index_path) == bound['split_indices.npz'], 'Indices changed while loading')
    _require(indices.ndim == 1 and indices.dtype == np.dtype('int64')
             and len(indices) and np.all(indices[1:] > indices[:-1]), 'Invalid development indices')
    _require([row['sample_index'] for row in rows] == list(range(len(rows))), 'Manifest coverage is not canonical')
    expected = [r['sample_index'] for r in rows if r['split'] == split]
    _require(np.array_equal(indices, expected), 'Development indices disagree with manifest')
    subjects, stored_ids = [], []
    for index in indices:
        row = rows[int(index)]
        subject = row['subject_id']
        _require(row['status'] == 'retained' and isinstance(subject, str)
                 and row['candidate_subject_ids'] == [subject]
                 and policy['subject_to_split'].get(subject) == split
                 and policy['component_to_split'].get(row['component_id']) == split,
                 'Development row lacks an unambiguous subject in the requested split')
        subjects.append(subject)
        stored_ids.append(row['stored_label_id'])
    _require(len(indices) == validation['sample_counts'][split], 'Validated development sample count differs')
    stat = _verified_archive_hash(archive, validation['archive_sha256'])
    descriptors = _member_headers(archive)
    _require(list(descriptors['EEG.npy']['shape']) == validation['archive_schema']['shape']
             and descriptors['EEG.npy']['shape'][0] == len(rows), 'Validated archive shape differs')
    _require(_stat_key(archive) == stat, 'Source archive changed while reading headers')
    return DevelopmentDataset(archive, split, indices, subjects, stored_ids, descriptors,
                              validation['archive_sha256'], stat)
