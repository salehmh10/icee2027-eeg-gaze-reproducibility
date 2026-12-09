"""Separate B+ protocol, immutable evidence and resumable storage. No import I/O."""
from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path
import re

from .research_ensemble_common import (
    ROOT, canonical_hash, digest, freeze_json, now, read_json, require, write_json,
)

CONFIG = ROOT / 'configs/research_bplus_v1.json'
OUTPUT = ROOT / 'artifacts/research_bplus_v1'
PARENT = ROOT / 'artifacts/research_final_test_v2'
PROTOCOL_ID = 'bplus_personal_calibration_v1'
NEW_SOURCES = (
    'configs/research_bplus_v1.json', 'scripts/bp_00_calibration.py',
    *('src/eeg_gaze/research_bplus_' + name + '.py' for name in
      ('common', 'sampling', 'math', 'features', 'data', 'results', 'workflow')),
    *('tests/test_research_bplus_' + name + '.py' for name in
      ('sampling', 'math', 'features', 'data', 'results', 'workflow')),
)


def checked_config(config):
    require(config.get('protocol_id') == PROTOCOL_ID, 'Wrong B+ protocol')
    require(config.get('calibration_budgets') == list(range(10, 201, 10)),
            'B+ v1 requires exactly the twenty budgets 10,20,...,200')
    require(config.get('baseline_budget') == 0 and config.get('support_recordings') == 2,
            'Need a separate K=0 baseline and the first two support recordings')
    require(config.get('support_repeats') == 10 and config.get('seed_ids') == [11,22,33,44,55],
            'Frozen repeats or trained seed roster differs')
    require(config.get('output_methods') == ['bias', 'axis_affine', 'full_affine']
            and config.get('feature_method') == 'feature_ridge', 'Unknown adaptation methods')
    require(config.get('regularization_grid') == [0.001,0.01,0.1,1.0,10.0],
            'B+ v1 regularization grid changed')
    require(config.get('base_training') is False and config.get('backbone_updates') is False
            and config.get('cooling_seconds') == 0, 'Only fixed-backbone personal calibration is registered')
    require(config.get('parent_output') == PARENT.relative_to(ROOT).as_posix()
            and config.get('output_root') == OUTPUT.relative_to(ROOT).as_posix(), 'Output roots differ')
    return config


def project_file(relative):
    require(isinstance(relative, str) and relative, 'Missing project-relative path')
    value = Path(relative)
    require(not value.is_absolute() and '..' not in value.parts, 'Unsafe project path')
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT.resolve()), 'Path escapes project')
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
        require(hashlib.sha256(data).hexdigest() == expected, 'B+ source changed during snapshot')
        path = OUTPUT / 'source_snapshot' / relative
        if path.exists():
            require(path.read_bytes() == data, 'Frozen B+ snapshot changed')
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


def verify_prepared(prepared):
    require(prepared.get('protocol_id') == PROTOCOL_ID
            and prepared.get('source_sha256') == source_hashes(), 'B+ sources/config changed after freeze')
    require(prepared.get('config') == checked_config(read_json(CONFIG)), 'B+ config differs from preparation')
    require(read_json(OUTPUT / 'prepared.json') == prepared, 'Passed B+ preparation differs from disk')
    for relative, expected in prepared['input_sha256'].items():
        require(digest(project_file(relative)) == expected, 'B+ bound input changed: ' + relative)
    # Keep all historical protections intact, including old source snapshots.
    from .research_final_common import verify_sources
    parent = read_json(PARENT / 'prepared.json')
    verify_sources(parent)
    return parent


def save_arrays(path, **arrays):
    """An incomplete temporary file is never a completed cache."""
    import numpy as np
    path = Path(path)
    require(path.resolve().is_relative_to(OUTPUT.resolve()), 'Array output escapes B+')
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
    """OS advisory lock releases on crashes; no stale lock blocks resume."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / '.run.lock'
    stream = path.open('a+b')
    locked = False
    try:
        if path.stat().st_size == 0:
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
            raise RuntimeError('Another B+ process holds the run lock') from exc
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
