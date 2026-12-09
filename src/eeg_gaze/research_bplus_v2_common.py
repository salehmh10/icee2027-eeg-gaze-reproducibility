"""Isolated B+ v2 evidence and storage; importing this module performs no I/O."""
from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path
import re

from .research_ensemble_common import (
    ROOT, canonical_hash, digest, freeze_json, now, read_json, require, write_json,
)

CONFIG = ROOT / 'configs/research_bplus_v2.json'
OUTPUT = ROOT / 'artifacts/research_bplus_v2'
PARENT = ROOT / 'artifacts/research_bplus_v1'
AB_PARENT = ROOT / 'artifacts/research_final_test_v2'
PROTOCOL_ID = 'bplus_recording_calibration_v2'
NEW_SOURCES = (
    'configs/research_bplus_v2.json', 'scripts/bp_01_calibration_v2.py',
    *('src/eeg_gaze/research_bplus_v2_' + name + '.py' for name in
      ('common', 'data', 'math', 'results', 'workflow')),
    *('tests/test_research_bplus_v2_' + name + '.py' for name in
      ('data', 'math', 'results', 'workflow')),
)


def checked_config(config):
    require(config.get('protocol_id') == PROTOCOL_ID, 'Wrong B+ v2 protocol')
    require(config.get('calibration_budgets') == list(range(10, 201, 10)),
            'B+ v2 requires the twenty budgets 10,20,...,200')
    require(config.get('baseline_budget') == 0 and config.get('support_recordings') == 2,
            'Need K=0 baseline and exactly two support recordings')
    require(config.get('support_repeats') == 10 and config.get('seed_ids') == [11,22,33,44,55],
            'B+ v2 repeats or seed roster differs')
    require(config.get('base_training') is False and config.get('backbone_updates') is False
            and config.get('cooling_seconds') == 0,
            'B+ v2 requires frozen base models without a cooling schedule')
    require(config.get('parent_output') == PARENT.relative_to(ROOT).as_posix()
            and config.get('output_root') == OUTPUT.relative_to(ROOT).as_posix(),
            'B+ v2 output roots differ')
    return config


def project_file(relative):
    require(isinstance(relative, str) and relative, 'Missing project-relative path')
    value = Path(relative)
    require(not value.is_absolute() and '..' not in value.parts, 'Unsafe project path')
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT.resolve()), 'Path escapes project')
    return path


def output_file(relative):
    require(isinstance(relative, str) and relative, 'Missing B+ v2 artifact path')
    value = Path(relative)
    require(not value.is_absolute() and '..' not in value.parts, 'Unsafe B+ v2 artifact path')
    path = (OUTPUT / value).resolve()
    require(path.is_relative_to(OUTPUT.resolve()), 'Artifact escapes B+ v2')
    return path


def safe_stem(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_./-]+', value)
            and '..' not in value, 'Unsafe artifact identity')
    return value.replace('/', '__')


def source_hashes():
    return {name: digest(ROOT / name) for name in NEW_SOURCES}


def snapshot(prepared):
    for relative, expected in prepared['source_sha256'].items():
        data = project_file(relative).read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, 'B+ v2 source changed during snapshot')
        path = output_file('source_snapshot/' + relative)
        if path.exists():
            require(path.read_bytes() == data, 'Frozen B+ v2 snapshot changed')
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


def _verify_closure(directory, status):
    closure = read_json(directory / 'closure.json')
    require(closure.get('status') == status, 'Parent research stage is not closed')
    for key, filename in (('prepared_sha256', 'prepared.json'),
                          ('selection_sha256', 'selection.json'),
                          ('test_summary_sha256', 'test_summary.json')):
        require(closure.get(key) == digest(directory / filename),
                'Parent closure evidence changed: ' + filename)
    return closure


def verify_prepared(prepared):
    require(isinstance(prepared, dict) and prepared.get('protocol_id') == PROTOCOL_ID
            and prepared.get('source_sha256') == source_hashes(),
            'B+ v2 sources/config changed after freeze')
    require(prepared.get('config') == checked_config(read_json(CONFIG)),
            'B+ v2 config differs from preparation')
    require(read_json(OUTPUT / 'prepared.json') == prepared,
            'Passed B+ v2 preparation differs from disk')
    inputs = prepared.get('input_sha256')
    require(isinstance(inputs, dict), 'Missing B+ v2 parent bindings')
    for directory in (PARENT, AB_PARENT):
        for filename in ('prepared.json', 'closure.json', 'selection.json', 'test_summary.json'):
            relative = (directory / filename).relative_to(ROOT).as_posix()
            require(relative in inputs, 'Missing parent binding: ' + relative)
    for relative, expected in inputs.items():
        require(digest(project_file(relative)) == expected, 'B+ v2 bound input changed: ' + relative)
    from .research_bplus_common import verify_prepared as verify_v1
    old = read_json(PARENT / 'prepared.json')
    parent = verify_v1(old)
    require(read_json(AB_PARENT / 'prepared.json') == parent, 'B+ v2 A/B parent differs')
    require(prepared.get('parent_prepared_sha256') == digest(PARENT / 'prepared.json'),
            'B+ v2 preparation does not bind its v1 parent')
    for key in ('partitions', 'roster', 'geometry'):
        require(prepared.get(key) == old.get(key), 'B+ v2 changed frozen v1 ' + key)
    _verify_closure(PARENT, 'B_plus_completed')
    _verify_closure(AB_PARENT, 'A_and_B_closed')
    return {'ab': parent, 'bplus_v1': old}


def save_arrays(path, **arrays):
    """Atomically write only v2 output; callers freeze a JSON completion record."""
    import numpy as np
    path = Path(path)
    require(path.resolve().is_relative_to(OUTPUT.resolve()), 'Array output escapes B+ v2')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def state(**fields):
    path = OUTPUT / 'queue_state.json'
    previous = read_json(path) if path.exists() else {}
    previous.update(fields, updated_at_utc=now())
    write_json(path, previous)


@contextlib.contextmanager
def exclusive_run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stream = (OUTPUT / '.run.lock').open('a+b')
    locked = False
    try:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = True
        yield
    except OSError as exc:
        if not locked:
            raise RuntimeError('Another B+ v2 process holds the run lock') from exc
        raise
    finally:
        if locked:
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_UN)
        stream.close()
