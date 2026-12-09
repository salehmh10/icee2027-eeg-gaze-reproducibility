"""Additive loader repair; the frozen C74 sources, roster and weights stay intact.

Twelve historical ratio checkpoints serialize subject IDs as NumPy Unicode
scalars. Permit only their scalar/dtype constructors in a temporary context.
The original loader still verifies SHA256, uses weights_only=True and mmap,
and validates the selected epoch, report, binding and fitted transform.

``check`` verifies/decodes checkpoint metadata on CPU; it never opens EEG or
constructs a model. Only an explicit ``run`` invokes the original test queue.
Separate, hash-bound compatibility records document the execution addition.
"""
from contextlib import contextmanager
import argparse
import gc
from pathlib import Path
import json
import time
import uuid

from . import c_icee_frozen_test as frozen

EXPECTED_MANIFEST_SHA256 = '84e860dcef01745d7b1c85d9febba77c0ed817af90b7b230cda83c403afdad32'
OUTPUT = frozen.OUTPUT / 'numpy_subject_compatibility_v1'
SOURCE_FILES = (
    'scripts/c_74_icee_frozen_test_compatible.py',
    'src/eeg_gaze/c_icee_test_compatibility.py',
)
ALLOWED_STATIC_GLOBALS = {'numpy._core.multiarray.scalar', 'numpy.dtype'}


@contextmanager
def subject_metadata_compatibility():
    import numpy as np
    import torch

    with torch.serialization.safe_globals([
        np._core.multiarray.scalar, np.dtype, type(np.dtype('U1')),
    ]):
        yield


def _contract(root):
    frozen.require(frozen.digest(root / frozen.OUTPUT / 'frozen_manifest.json')
                   == EXPECTED_MANIFEST_SHA256, 'Original frozen ICEE manifest changed')
    manifest = frozen.load_manifest(root)
    # Verify the original implementations before invoking any of their loaders.
    for relative, expected in manifest['source_sha256'].items():
        frozen.require(frozen.digest(frozen.local_path(root, relative)) == expected,
                       f'Frozen source changed: {relative}')
    return {
        'repair_id': 'numpy_unicode_subject_metadata_v1',
        'frozen_manifest_sha256': EXPECTED_MANIFEST_SHA256,
        'source_sha256': {p: frozen.digest(root / p) for p in SOURCE_FILES},
        'allowed_globals': sorted(ALLOWED_STATIC_GLOBALS) + ['numpy.dtypes.StrDType'],
        'weights_only': True, 'mmap': True,
        'scope': 'Read existing NumPy Unicode subject IDs; no weight conversion or model change.',
        'selection_changed': False, 'original_sources_changed': False,
    }


def _completed_snapshot(root, manifest):
    result = {}
    out = root / frozen.OUTPUT
    for job in manifest['jobs']:
        row = frozen.completed_record(root, out, job, EXPECTED_MANIFEST_SHA256)
        if row is not None:
            result[job['job_id']] = {
                'record_file_sha256': frozen.digest(out / 'runs' / job['job_id'] / 'record.json'),
                'prediction_sha256': row['prediction_sha256'],
            }
    return result


def check(root):
    """Validate every frozen checkpoint without model inference or EEG access."""
    import torch
    from . import c_icee_test_inference as inference

    root = Path(root).resolve()
    began = time.perf_counter()
    with frozen.queue_lock(root / frozen.OUTPUT):
        contract = _contract(root)
        out = root / OUTPUT
        contract_path = out / 'contract.json'
        if contract_path.exists():
            frozen.require(frozen.read_json(contract_path) == contract,
                           'Compatibility implementation changed since its recorded contract')
        preflight = frozen.check(root)
        frozen.require(preflight['status'] == 'ready', 'Required frozen inputs are unavailable')
        manifest = frozen.load_manifest(root)
        previous = _completed_snapshot(root, manifest)
        checks = []
        for index, job in enumerate(manifest['jobs'], 1):
            path = frozen.local_path(root, job['checkpoint_path'])
            unexpected = sorted(torch.serialization.get_unsafe_globals_in_checkpoint(path))
            frozen.require(set(unexpected) <= ALLOWED_STATIC_GLOBALS,
                           f"Unexpected checkpoint type: {job['job_id']}: {unexpected}")
            with subject_metadata_compatibility():
                payload, transform = inference._checkpoint_and_transform(root, job)
            checks.append({'job_id': job['job_id'], 'checkpoint_sha256': job['checkpoint_sha256'],
                           'selected_epoch': payload['epoch'], 'additional_globals': unexpected})
            del payload, transform
            gc.collect()
            if index == 1 or index % 10 == 0:
                print(f'CPU checkpoint compatibility: {index}/140', flush=True)
        frozen.require(_completed_snapshot(root, manifest) == previous,
                       'Existing completed outputs changed during compatibility check')
        frozen.require(_contract(root) == contract, 'Compatibility contract changed during check')
        if not contract_path.exists():
            frozen.write_json(contract_path, contract, exclusive=True)
        report = {
            'status': 'ready', 'at_utc': frozen.now(),
            'frozen_manifest_sha256': EXPECTED_MANIFEST_SHA256,
            'contract_sha256': frozen.digest(contract_path),
            'environment_versions': frozen.environment_versions(),
            'available_weights': preflight['available_weights'],
            'available_checkpoint_gib': preflight['available_checkpoint_gib'],
            'validated_checkpoint_payloads': len(checks),
            'checkpoints_requiring_numpy_metadata': sum(bool(c['additional_globals']) for c in checks),
            'completed_evaluations': len(previous), 'remaining_evaluations': len(checks) - len(previous),
            'preserved_completed_outputs': previous, 'checkpoint_checks': checks,
            'elapsed_seconds': time.perf_counter() - began,
            'training_performed': False, 'test_arrays_accessed': False, 'test_evaluated': False,
        }
        report['report_sha256'] = frozen.canonical_hash(report)
        frozen.write_json(out / 'check.json', report)
        return report


def run(root):
    """User-started execution of the unchanged queue, with a recorded loader context."""
    root = Path(root).resolve()
    out = root / OUTPUT
    contract = _contract(root)
    contract_path = out / 'contract.json'
    frozen.require(contract_path.exists() and frozen.read_json(contract_path) == contract,
                   'Run this compatible launcher with check before run')
    report = frozen.read_json(out / 'check.json')
    frozen.require(report.get('report_sha256') == frozen.canonical_hash(
        {k: v for k, v in report.items() if k != 'report_sha256'}), 'Compatibility check report changed')
    frozen.require(report['status'] == 'ready' and report['validated_checkpoint_payloads'] == 140
                   and report['contract_sha256'] == frozen.digest(contract_path)
                   and report['environment_versions'] == frozen.environment_versions()
                   and report['frozen_manifest_sha256'] == EXPECTED_MANIFEST_SHA256,
                   'Compatibility check is incomplete or belongs to a different contract/runtime')
    manifest = frozen.load_manifest(root)
    before = _completed_snapshot(root, manifest)
    frozen.require(all(before.get(k) == v for k, v in report['preserved_completed_outputs'].items()),
                   'Previously completed results changed since compatibility check')
    receipt = {
        'started_at_utc': frozen.now(), 'frozen_manifest_sha256': EXPECTED_MANIFEST_SHA256,
        'contract_sha256': frozen.digest(contract_path), 'check_file_sha256': frozen.digest(out / 'check.json'),
        'completed_before': before, 'status': 'started', 'training_performed': False,
    }
    receipt_path = out / 'executions' / (uuid.uuid4().hex + '.json')
    frozen.write_json(receipt_path, receipt, exclusive=True)
    try:
        with subject_metadata_compatibility():
            result = frozen.run(root)
    except BaseException as exc:
        receipt.update(status='interrupted_or_failed', error_type=type(exc).__name__, error=str(exc))
        raise
    else:
        receipt['status'] = 'completed'
        return result
    finally:
        receipt['finished_at_utc'] = frozen.now()
        after = _completed_snapshot(root, manifest)
        receipt['completed_after'] = after
        receipt['previous_results_unchanged'] = all(after.get(k) == v for k, v in before.items())
        receipt['receipt_sha256'] = frozen.canonical_hash(receipt)
        frozen.write_json(receipt_path, receipt)
        frozen.require(receipt['previous_results_unchanged'], 'Existing completed outputs changed')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'run', 'summarize'))
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    result = frozen.summarize(root) if args.command == 'summarize' else globals()[args.command](root)
    hidden = {'checkpoint_checks', 'preserved_completed_outputs', 'main', 'supplemental'}
    print(json.dumps({k: v for k, v in result.items() if k not in hidden}, indent=2), flush=True)
