"""Independent, append-only A/B closure evidence; no work on import."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/research_ensemble_closure_v1.json'
OUTPUT = ROOT / 'artifacts/research_ensemble_closure_v1'
SOURCES = (
    'configs/research_ensemble_closure_v1.json',
    'scripts/ab_08_ensemble_closure.py',
    *('src/eeg_gaze/research_ensemble_' + name + '.py' for name in
      ('common', 'data', 'models', 'references', 'scoring', 'workflow')),
    'src/eeg_gaze/development_data.py',
    'src/eeg_gaze/regression_metrics.py',
    'tests/test_research_ensemble_scoring.py',
    'tests/test_research_ensemble_guards.py',
)


def require(value, message):
    if not value:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    path = Path(path)
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
            (after.st_size, after.st_mtime_ns, after.st_ctime_ns), f'File changed while hashing: {path}')
    return h.hexdigest()


def canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=True, allow_nan=False).encode('ascii')
    return hashlib.sha256(payload).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def freeze_json(path, value):
    path = Path(path)
    if path.exists():
        require(read_json(path) == value, f'Immutable evidence differs: {path}')
    else:
        write_json(path, value)


def project_path(relative):
    path = (ROOT / relative).resolve()
    require(path.is_relative_to(ROOT.resolve()), f'Path escapes project: {relative}')
    return path


def source_hashes():
    return {name: digest(ROOT / name) for name in SOURCES}


def verify_sources(prepared):
    require(prepared['source_sha256'] == source_hashes(),
            'Closure code/config changed after preparation. Do not overwrite frozen evidence.')


def verify_member_files(member):
    for field in ('run_json', 'checkpoint'):
        path = project_path(member[field + '_path'])
        require(digest(path) == member[field + '_sha256'], f'Frozen {field} changed: {member["member_id"]}')


def snapshot(prepared):
    for relative, expected in prepared['source_sha256'].items():
        payload = (ROOT / relative).read_bytes()
        require(hashlib.sha256(payload).hexdigest() == expected, 'Source changed during snapshot')
        target = OUTPUT / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            require(target.read_bytes() == payload, f'Snapshot differs: {relative}')
        else:
            target.write_bytes(payload)
