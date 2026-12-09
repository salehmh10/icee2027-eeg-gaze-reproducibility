"""Operational disk guard for the frozen 12-job full-augmentation experiment.

No numerical code, checkpoint schema, sampling, stopping or runtime is changed.
The original queue is invoked only by explicit run, after checking capacity.
Only checkpoint capacity is checked; no extra page-file reserve is imposed.
No filesystem cleanup, relocation or Windows configuration change is performed.
"""
from contextlib import contextmanager
from pathlib import Path
import shutil

import torch

from . import c_full_augmentation_utility as queue
from . import c_full_augmentation_training as engine
from .c_generator_training import _read, _require, _sha, _signature
from .c_generator_control import atomic_json

GIB = 1024**3
REPORT = 'reports/full_augmentation_resume_20261127'


def guarded_requirement(root, contract, original):
    result = original(root, contract)
    required = result['required_free_bytes']
    return dict(result, original_required_free_bytes=result['required_free_bytes'],
                paging_allowance_bytes=0, required_free_bytes=required,
                sufficient=result['free_bytes'] >= required)


def checkpoint_payload_bytes(value):
    """Count unique tensor storage bytes, including current/best/optimizer states."""
    seen, total = set(), 0
    def visit(item):
        nonlocal total
        if isinstance(item, torch.Tensor):
            storage = item.untyped_storage()
            key = (str(item.device), storage.data_ptr(), storage.nbytes())
            if key not in seen:
                seen.add(key)
                total += storage.nbytes()
        elif isinstance(item, dict):
            for element in item.values(): visit(element)
        elif isinstance(item, (list, tuple)):
            for element in item: visit(element)
    visit(value)
    return total + 16 * 1024**2  # Metadata, ZIP headers, RNG, and training history.


def guarded_save(root, original_save, value, path):
    path = Path(path).resolve()
    allowed = (Path(root)/queue.OUTPUT/'runs').resolve()
    _require(path.is_relative_to(allowed) and path.name in ('last.pt','selected.pt'),
             'Disk guard accepts only this full-augmentation queue checkpoint paths')
    required = checkpoint_payload_bytes(value)
    free = shutil.disk_usage(path.parent).free
    if free < required:
        raise OSError(28, f'Checkpoint write not started: need {required/GIB:.2f} GiB free '
                      f'(checkpoint payload and serialization overhead), have {free/GIB:.2f} GiB. '
                      'Previous complete checkpoint remains unchanged.')
    # This is the original atomic writer: target replacement only after a full successful save.
    return original_save(value, path)


@contextmanager
def disk_guards(root):
    original_requirement = queue.disk_requirement
    original_raw = engine.atomic_torch_save
    original_population = engine.population.atomic_torch_save
    queue.disk_requirement = lambda root, contract: guarded_requirement(root, contract, original_requirement)
    engine.atomic_torch_save = lambda value, path: guarded_save(root, original_raw, value, path)
    engine.population.atomic_torch_save = lambda value, path: guarded_save(root, original_population, value, path)
    try:
        yield
    finally:
        queue.disk_requirement = original_requirement
        engine.atomic_torch_save = original_raw
        engine.population.atomic_torch_save = original_population


def check(root):
    root = Path(root).resolve()
    manifest = _read(root/queue.OUTPUT/'manifest.json')
    contract = manifest['contract']
    _require(manifest['signature'] == _signature(contract), 'Frozen queue manifest differs')
    _require(contract['jobs'] == queue.jobs_in_order() and len(contract['jobs']) == 12,
             'Expected only G6, G8 v2 and ZUNA, four predictors each')
    for relative, digest in contract['code_sha256'].items():
        _require(_sha(root/relative) == digest, f'Frozen numerical/queue source changed: {relative}')
    disk = guarded_requirement(root, contract, queue.disk_requirement)
    result = dict(status='ready_to_resume' if disk['sufficient'] else 'needs_free_disk_space',
        signature=manifest['signature'], completed_job_reports=12-disk['remaining_jobs'],
        remaining_jobs=disk['remaining_jobs'], disk=disk,
        additional_free_bytes_needed=max(0,disk['required_free_bytes']-disk['free_bytes']),
        rationale='Extra 8 GiB page-file reserve removed at user request. Original queue file budget is unchanged; writes check checkpoint payload plus serialization overhead.',
        previous_checkpoint_preserved=True, training_started=False, models_constructed=0,
        optimizer_steps=0, test_evaluated=False, historical_files_deleted=False,
        files_relocated=False, windows_settings_changed=False)
    atomic_json(root/REPORT/'readiness.json',result)
    return result


def run(root):
    readiness = check(root)
    disk = readiness['disk']
    if not disk['sufficient']:
        raise SystemExit(f'No training started. Need {disk["required_free_bytes"]/GIB:.2f} GiB free on D:, '
                         f'have {disk["free_bytes"]/GIB:.2f} GiB. '
                         f'Free an additional {readiness["additional_free_bytes_needed"]/GIB:.2f} GiB and run again.')
    with disk_guards(root):
        return queue.run(root)
