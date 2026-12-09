"""Isolated B+ v3 evidence and storage; importing this module performs no I/O."""
from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path
import re

from .research_ensemble_common import (
    ROOT, canonical_hash, digest, freeze_json, now, read_json, require, write_json,
)

CONFIG = ROOT / 'configs/research_bplus_v3.json'
OUTPUT = ROOT / 'artifacts/research_bplus_v3'
PARENT = ROOT / 'artifacts/research_bplus_v2'
V1_PARENT = ROOT / 'artifacts/research_bplus_v1'
AB_PARENT = ROOT / 'artifacts/research_final_test_v2'
PROTOCOL_ID = 'bplus_all_recordings_k200_v3'
NEW_SOURCES = (
    'configs/research_bplus_v3.json', 'scripts/bp_02_calibration_v3.py',
    *('src/eeg_gaze/research_bplus_v3_' + name + '.py' for name in
      ('common', 'data', 'math', 'sampling', 'results', 'workflow')),
    *('tests/test_research_bplus_v3_' + name + '.py' for name in
      ('data', 'math', 'sampling', 'results', 'workflow')),
)


def checked_config(config):
    require(config.get('protocol_id') == PROTOCOL_ID, 'Wrong B+ v3 protocol')
    require(config.get('calibration_budgets') == [200], 'B+ v3 uses only K=200')
    require('baseline_budget' in config and config['baseline_budget'] is None
            and config.get('evaluate_uncalibrated') is False
            and config.get('support_recordings') == 'all_available',
            'V3 uses every available recording and must not reevaluate K=0')
    require(config.get('support_repeats') == 10 and config.get('seed_ids') == [11,22,33,44,55],
            'B+ v3 repeats or seed roster differs')
    require(config.get('base_training') is False and config.get('backbone_updates') is False
            and config.get('cooling_seconds') == 0,
            'B+ v3 requires frozen base models without a cooling schedule')
    require(config.get('parent_output') == PARENT.relative_to(ROOT).as_posix()
            and config.get('output_root') == OUTPUT.relative_to(ROOT).as_posix(),
            'B+ v3 output roots differ')
    require(config.get('expected_recording_counts') == {
        'EP65': 6, 'EP72': 6, 'EP74': 6, 'EP82': 6, 'EP88': 5, 'EP93': 6, 'EP94': 6, 'EP97': 6},
        'All original identities must retain their actual recording counts')
    require(config.get('sampling_seed') == 20261101, 'Unexpected shared sampling seed')
    return config


def project_file(relative):
    require(isinstance(relative, str) and relative, 'Missing project-relative path')
    value = Path(relative)
    require(not value.is_absolute() and '..' not in value.parts, 'Unsafe project path')
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT.resolve()), 'Path escapes project')
    return path


def output_file(relative):
    require(isinstance(relative, str) and relative, 'Missing B+ v3 artifact path')
    value = Path(relative)
    require(not value.is_absolute() and '..' not in value.parts, 'Unsafe B+ v3 artifact path')
    path = (OUTPUT / value).resolve()
    require(path.is_relative_to(OUTPUT.resolve()), 'Artifact escapes B+ v3')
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
        require(hashlib.sha256(data).hexdigest() == expected, 'B+ v3 source changed during snapshot')
        path = output_file('source_snapshot/' + relative)
        if path.exists():
            require(path.read_bytes() == data, 'Frozen B+ v3 snapshot changed')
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
            'B+ v3 sources/config changed after freeze')
    require(prepared.get('config') == checked_config(read_json(CONFIG)),
            'B+ v3 config differs from preparation')
    require(read_json(OUTPUT / 'prepared.json') == prepared,
            'Passed B+ v3 preparation differs from disk')
    inputs = prepared.get('input_sha256')
    require(isinstance(inputs, dict), 'Missing B+ v3 parent bindings')
    for directory in (PARENT, V1_PARENT, AB_PARENT):
        for filename in ('prepared.json', 'closure.json', 'selection.json', 'test_summary.json'):
            relative = (directory / filename).relative_to(ROOT).as_posix()
            require(relative in inputs, 'Missing parent binding: ' + relative)
    for relative, expected in inputs.items():
        require(digest(project_file(relative)) == expected, 'B+ v3 bound input changed: ' + relative)
    from .research_bplus_v2_common import verify_prepared as verify_v2
    old = read_json(PARENT / 'prepared.json')
    parents = verify_v2(old)
    require(read_json(AB_PARENT / 'prepared.json') == parents['ab'], 'B+ v3 A/B parent differs')
    require(prepared.get('parent_prepared_sha256') == digest(PARENT / 'prepared.json'),
            'B+ v3 preparation does not bind its v2 parent')
    for key in ('roster', 'geometry'):
        require(prepared.get(key) == old.get(key), 'B+ v3 changed frozen v2 ' + key)
    from .research_bplus_v3_sampling import validate_partitions
    validate_partitions(prepared['partitions'], repeats=prepared['config']['support_repeats'], budget=200)
    for split in ('validation', 'test'):
        require(set(prepared['partitions'][split]) == set(old['partitions'][split]),
                'B+ v3 changed validation/test identities')
        for subject, part in prepared['partitions'][split].items():
            before = old['partitions'][split][subject]
            require(part['all_indices'] == sorted(before['support_indices'] + before['query_indices'])
                    and part['recording_counts'] == before['recording_counts'],
                    'B+ v3 changed the retained sample universe or recording provenance')
    _verify_closure(PARENT, 'B_plus_v2_completed')
    _verify_closure(V1_PARENT, 'B_plus_completed')
    _verify_closure(AB_PARENT, 'A_and_B_closed')
    return {**parents, 'v2': old}


def save_arrays(path, **arrays):
    """Atomically write only v3 output; callers freeze a JSON completion record."""
    import numpy as np
    path = Path(path)
    require(path.resolve().is_relative_to(OUTPUT.resolve()), 'Array output escapes B+ v3')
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
            raise RuntimeError('Another B+ v3 process holds the run lock') from exc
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
