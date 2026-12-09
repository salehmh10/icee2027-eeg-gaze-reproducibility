"""Part B metadata contracts. Importing this module does not touch any dataset.

Prepared manually for development only. No test-opening or final-test API exists.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / 'configs/part_b_protocol.json'
OUTPUT_ROOT = ROOT / 'artifacts/part_b_development'
SOURCE_FILES = (
    'configs/part_b_protocol.json',
    'src/eeg_gaze/part_b_common.py',
    'src/eeg_gaze/part_b_data.py',
    'src/eeg_gaze/part_b_models.py',
    'src/eeg_gaze/part_b_training.py',
    'src/eeg_gaze/development_data.py',
    'src/eeg_gaze/regression_metrics.py',
    'src/eeg_gaze/training_state.py',
    'src/eeg_gaze/data/io.py',
    'src/eeg_gaze/data/split_validation.py',
    'src/eeg_gaze/data/clean_split.py',
    'src/eeg_gaze/data/deduplicate.py',
    'scripts/b_01_prepare_development.py',
    'scripts/b_02_train_baseline.py',
    'scripts/b_03_compare_preprocessing.py',
    'scripts/b_04_train_proposed.py',
    'scripts/b_05_ablate_model.py',
    'scripts/b_06_repeat_finalists.py',
    'scripts/b_07_summarize_development.py',
)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    """Atomic strict JSON; no NaN/Infinity or partial reports."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def code_hashes(root=ROOT):
    return {name: digest(Path(root) / name) for name in SOURCE_FILES}


def load_prepared(root=ROOT):
    """Verify the source contract and A0 certificates, without loading EEG/XY."""
    root = Path(root).resolve()
    path = root / 'artifacts/part_b_development/prepared.json'
    if not path.is_file():
        raise ValueError('Run b_01_prepare_development.py manually first.')
    prepared = json.loads(path.read_text(encoding='utf-8'))
    if prepared.get('schema_version') != 1 or prepared.get('status') != 'prepared':
        raise ValueError('Prepared metadata has an unsupported schema or status.')
    config_path = root / 'configs/part_b_protocol.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    data = config['data']
    if prepared.get('protocol_id') != config['protocol_id']:
        raise ValueError('Prepared Part B protocol differs from configuration.')
    if prepared.get('config_sha256') != digest(config_path):
        raise ValueError('Part B configuration changed after preparation.')
    if prepared.get('code_and_protocol_sha256') != code_hashes(root):
        raise ValueError('Part B code changed after preparation; do not mix runs across revisions.')
    for flag in ('test_arrays_accessed', 'test_evaluated'):
        if prepared.get(flag) is not False:
            raise ValueError('Prepared metadata violates the sealed-test contract.')
    split_dir = Path(prepared['split_dir'])
    if not split_dir.is_absolute():
        split_dir = root / split_dir
    if split_dir.resolve() != (root / data['split_dir']).resolve():
        raise ValueError('Prepared A0 split path differs from the configured source.')
    if Path(prepared['archive_path']).resolve() != Path(data['archive_path']).resolve():
        raise ValueError('Prepared EEG archive path differs from the configured source.')
    for key in ('archive_sha256', 'validation_sha256', 'train_subjects', 'validation_subjects'):
        if prepared.get(key) != data[key]:
            raise ValueError(f'Prepared {key} differs from configuration.')
    proof = split_dir / 'validation.json'
    if digest(proof) != prepared['validation_sha256']:
        raise ValueError('A0 validation certificate changed.')
    validation = json.loads(proof.read_text(encoding='utf-8'))
    if validation.get('status') != 'passed' or validation.get('accepted_for_training') is not True:
        raise ValueError('A0 split is not accepted for development.')
    if validation.get('archive_sha256') != prepared['archive_sha256']:
        raise ValueError('Prepared archive identity differs from A0.')
    if prepared.get('input_artifact_sha256') != validation['input_artifact_sha256']:
        raise ValueError('Prepared proof bindings differ from A0.')
    for name, expected in validation['input_artifact_sha256'].items():
        if Path(name).name != name or digest(split_dir / name) != expected:
            raise ValueError(f'A0 evidence changed: {name}')
    return prepared


def snapshot_sources(destination, hashes):
    for name, expected in hashes.items():
        payload = (ROOT / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f'Source changed during setup: {name}')
        target = Path(destination) / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)


def verify_completed_run(directory, *, profile, experiment, seed):
    """Inspect a completed development record and checkpoint bytes, no inference."""
    directory = Path(directory)
    record = json.loads((directory / 'run.json').read_text(encoding='utf-8'))
    if (record.get('profile'), record.get('experiment'), record.get('seed')) != (profile, experiment, seed):
        raise ValueError(f'Run identity differs from its location: {directory}')
    if record.get('status') != 'completed':
        raise ValueError(f'Run is not completed: {directory}')
    if any(record.get(flag) is not False for flag in ('test_arrays_accessed', 'test_evaluated')):
        raise ValueError('Run violates sealed-test development policy.')
    for kind in ('best', 'last'):
        if digest(directory / f'{kind}.pt') != record.get(f'{kind}_checkpoint_sha256'):
            raise ValueError(f'{kind} checkpoint hash differs: {directory}')
    binding = record['comparison_binding']
    if binding['code_and_protocol_sha256'] != code_hashes():
        raise ValueError('Run was produced by a different code revision.')
    if binding['config_sha256'] != digest(CONFIG_PATH):
        raise ValueError('Run configuration is no longer current.')
    if binding['prepared_sha256'] != digest(OUTPUT_ROOT / 'prepared.json'):
        raise ValueError('Run preparation metadata is no longer current.')
    history = record.get('history', [])
    epoch = record.get('last_complete_epoch')
    if not isinstance(epoch, int) or epoch < 1 or len(history) != epoch:
        raise ValueError('Run lacks consecutive completed epoch records.')
    if [row['epoch'] for row in history] != list(range(1, epoch + 1)):
        raise ValueError('Run history is not consecutive.')
    best = record.get('best_epoch')
    if not isinstance(best, int) or not 1 <= best <= epoch:
        raise ValueError('Missing best validation epoch.')
    if record.get('best_validation_metrics') != history[best - 1]['validation_metrics']:
        raise ValueError('Best metrics differ from their epoch record.')
    return record
