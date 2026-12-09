"""Read-only integrity audit for a journaled, fixed-noise checkpoint bank.

No directories or files are created, no model is constructed, and uncommitted
EEG contents are not inspected. A completed bank additionally receives a full
file checksum check. This audit supplies progress; it never repairs a journal
or decides that a mismatched artifact may be overwritten.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from .c_generator_training import _read, _require, _sha, _signature
from .c_synthetic_banks import _array_sha


def _positive_integer(value, name):
    _require(not isinstance(value, bool) and isinstance(value, Integral) and value > 0,
             f'{name} must be a positive integer')
    return int(value)


def _seconds(value, name):
    _require(not isinstance(value, bool) and isinstance(value, Real)
             and math.isfinite(value) and value >= 0, f'{name} must be finite nonnegative seconds')
    return float(value)


def _regular_file(path):
    _require(path.is_file() and not path.is_symlink(), f'Expected a regular bank file: {path.name}')


def audit_bank(directory, *, identity, initial, batch_size=4, channels=128, time_samples=500):
    """Validate resumable bank state without invoking any writer or sampler.

    ``initial`` is the exact FP32 initial-noise array [N,C,T]. Every committed
    chunk, including any non-prefix chunk, is checked against its corresponding
    slice. A matching descriptor alone, with an optional empty commits directory
    and writer-owned ``eeg.npy.initializing`` scratch file, is a valid uncommitted
    initialization state. No other unexpected files are silently tolerated.

    ``complete`` requires a valid ``result.json``. All chunks committed without
    that certificate yield zero remaining rows but ``complete=False``; the
    writer may still need to finalize its certificate without generating EEG.
    """
    batch_size = _positive_integer(batch_size, 'batch_size')
    channels = _positive_integer(channels, 'channels')
    time_samples = _positive_integer(time_samples, 'time_samples')
    _require(isinstance(identity, Mapping), 'identity must be a mapping')
    identity = dict(identity)
    _require(isinstance(initial, np.ndarray) and initial.ndim == 3 and len(initial) > 0
             and initial.shape[1:] == (channels, time_samples) and initial.dtype == np.float32
             and np.isfinite(initial).all(), 'initial must be finite FP32 noise [N,C,T]')
    count = len(initial)
    summary = dict(existing_committed_rows=0, committed_batches=0, generation_seconds=0.,
                   complete=False, bank_sha256=None, remaining_rows=count)
    descriptor = dict(identity=identity, shape=[count, channels, time_samples], dtype='float32',
                      axis_order=['sample', 'channel', 'time'], units='original_archive_eeg_units',
                      batch_size=batch_size)
    # Canonical JSON comparison also distinguishes boolean and integer values,
    # unlike ordinary Python equality (where True == 1).
    expected_descriptor = _signature(descriptor)
    directory = Path(directory)
    _require(not directory.is_symlink(), 'Bank directory must not be a symlink')
    if not directory.exists():
        return summary
    _require(directory.is_dir(), 'Bank path must be a directory')
    entries = {path.name: path for path in directory.iterdir()}
    allowed = {'bank.json', 'eeg.npy', 'eeg.npy.initializing', 'commits', 'result.json'}
    _require(set(entries) <= allowed, 'Unexpected existing bank files or directories')
    if not entries:
        return summary
    _require('bank.json' in entries, 'Existing bank output has no descriptor')
    for name, path in entries.items():
        if name == 'commits':
            _require(path.is_dir() and not path.is_symlink(), 'commits must be a regular directory')
        else:
            _regular_file(path)
    saved_descriptor = _read(entries['bank.json'])
    _require(isinstance(saved_descriptor, dict) and _signature(saved_descriptor) == expected_descriptor,
             'Bank identity/schema changed')
    expected_ranges = {f'{start:08d}.json': (start, min(start + batch_size, count))
                       for start in range(0, count, batch_size)}
    commit_paths = ({path.name: path for path in entries['commits'].iterdir()}
                    if 'commits' in entries else {})
    _require(set(commit_paths) <= set(expected_ranges), 'Unexpected committed chunk or journal file')
    for path in commit_paths.values():
        _regular_file(path)
    if 'eeg.npy.initializing' in entries:
        _require('eeg.npy' not in entries and not commit_paths and 'result.json' not in entries,
                 'Initialization scratch file conflicts with committed bank state')
    if 'eeg.npy' not in entries:
        _require(not commit_paths and 'result.json' not in entries, 'Committed bank data is missing')
        return summary

    data_path = entries['eeg.npy']
    eeg = np.load(data_path, mmap_mode='r', allow_pickle=False)
    try:
        _require(isinstance(eeg, np.memmap) and eeg.shape == initial.shape and eeg.dtype == np.float32
                 and eeg.flags.c_contiguous, 'Bank EEG shape/dtype/layout changed')
        _require(data_path.stat().st_size == eeg.offset + eeg.nbytes, 'Bank EEG file length changed')
        durations = []
        commit_fields = {'identity', 'start', 'end', 'eeg_sha256', 'generation_seconds', 'initial_noise_sha256'}
        for name, (start, end) in expected_ranges.items():
            if name not in commit_paths:
                continue
            record = _read(commit_paths[name])
            _require(isinstance(record, dict) and set(record) == commit_fields,
                     f'Committed chunk schema changed: {name}')
            _require(_signature(record['identity']) == _signature(identity)
                     and type(record['start']) is int and type(record['end']) is int
                     and record['start'] == start and record['end'] == end,
                     f'Committed chunk identity/range changed: {name}')
            duration = _seconds(record['generation_seconds'], f'Committed chunk {name}')
            values = eeg[start:end]
            _require(np.isfinite(values).all(), f'Committed EEG is nonfinite: {name}')
            _require(record['eeg_sha256'] == _array_sha(values), f'Committed EEG checksum changed: {name}')
            _require(record['initial_noise_sha256'] == _array_sha(initial[start:end]),
                     f'Committed initial-noise checksum changed: {name}')
            durations.append(duration)
            summary['existing_committed_rows'] += end - start
            summary['committed_batches'] += 1
        summary['generation_seconds'] = math.fsum(durations)
        summary['remaining_rows'] = count - summary['existing_committed_rows']
        if 'result.json' not in entries:
            return summary
        result = _read(entries['result.json'])
        required = {'status', 'identity', 'samples', 'shape', 'eeg_sha256'}
        optional = {'dtype', 'units', 'eeg_file', 'generation_seconds', 'completed_at_utc'}
        _require(isinstance(result, dict) and required <= set(result) and set(result) <= required | optional,
                 'Completed bank result schema changed')
        _require(result['status'] == 'completed' and _signature(result['identity']) == _signature(identity)
                 and type(result['samples']) is int and result['samples'] == count
                 and _signature(result['shape']) == _signature([count, channels, time_samples])
                 and summary['committed_batches'] == len(expected_ranges), 'Completed bank result is inconsistent')
        for key, expected in (('dtype', 'float32'), ('units', 'original_archive_eeg_units'), ('eeg_file', 'eeg.npy')):
            _require(key not in result or result[key] == expected, f'Completed bank {key} changed')
        if 'generation_seconds' in result:
            duration = _seconds(result['generation_seconds'], 'Completed bank')
            _require(math.isclose(duration, summary['generation_seconds'], rel_tol=1e-12, abs_tol=1e-9),
                     'Completed bank generation time differs from journal')
        if 'completed_at_utc' in result:
            _require(isinstance(result['completed_at_utc'], str) and bool(result['completed_at_utc']),
                     'Completed bank timestamp must be a nonempty string')
        digest = _sha(data_path)
        _require(result['eeg_sha256'] == digest, 'Completed bank full-file checksum changed')
        summary.update(complete=True, bank_sha256=digest)
        return summary
    finally:
        mapping = getattr(eeg, '_mmap', None)
        if mapping is not None:
            mapping.close()
