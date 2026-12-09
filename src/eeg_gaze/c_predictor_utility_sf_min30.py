"""Explicit SF stopping-policy revision; preserve the original run provenance."""
from __future__ import annotations

import copy
from pathlib import Path
import shutil
import time

import numpy as np

from . import c_predictor_utility as base
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_predictor_utility_training import (
    SF_MINIMUM_30_ARMS, with_minimum_epochs, verify_completed, run_job,
)


LEGACY_OUTPUT = base.OUTPUT
OUTPUT = 'artifacts/c_predictor_utility_sf_min30_v1'
REVISION_ID = 'sf_minimum_30_except_real_duplicate_v1'
ENGINE = 'src/eeg_gaze/c_predictor_utility_training.py'
REVISION_CODE = ('src/eeg_gaze/c_predictor_utility_sf_min30.py',
                 'scripts/c_12_train_predictors_sf_min30.py')
RESET_ARMS = ('synthetic_g1', 'synthetic_g2', 'synthetic_g3')


def split_jobs(jobs):
    """Exactly fourteen completed jobs are protected, twenty-five remain."""
    _require(len(jobs) == 39 and len({(j['predictor'], j['arm']) for j in jobs}) == 39,
             'Unexpected parent queue')
    expected = {(p, arm) for p in base.PREDICTORS for arm in ('real_duplicate', *SF_MINIMUM_30_ARMS)}
    _require({(j['predictor'], j['arm']) for j in jobs} == expected,
             'Unexpected arm in the authorized parent queue')
    protected = [j for j in jobs if j['predictor'] == 'pyramidal_cnn'
                 or (j['predictor'] == 'sf_raw' and j['arm'] == 'real_duplicate')]
    fresh = [j for j in jobs if j not in protected]
    _require(len(protected) == 14 and len(fresh) == 25
             and sum(j['predictor'] == 'sf_raw' for j in fresh) == 12
             and sum(j['predictor'] == 'tcnet_no_tcn' for j in fresh) == 13,
             'Revision does not match the authorized remaining queue')
    return protected, fresh


def compare_parent_contracts(previous, current):
    """Only the training engine may change in the original queue's sources."""
    normalized = copy.deepcopy(current)
    for key in ('code_sha256', 'consumed_sha256'):
        _require(set(previous[key]) == set(current[key]), 'Parent source registry changed')
        normalized[key][ENGINE] = previous[key][ENGINE]
    _require(normalized == previous, 'Data, settings or unrelated sources changed since the parent run')


def caller_binding(contract, signature, job):
    arm = next(a for a in contract['arms'] if a['id'] == job['arm'])
    return dict(signature=signature, **job, seed=11,
                selection_sha256=contract['selection_sha256'],
                validation_binding=contract['validation_binding'], train_count=arm['total_count'],
                source_archive_sha256=contract['source_archive_sha256'])


def _legacy_binding(root, contract, signature, job):
    predictor = job['predictor']
    with np.load(root / contract['baselines'][predictor]['prediction_path'], allow_pickle=False) as data:
        subjects = data['subject_ids'].tolist()
        indices = data['source_indices'].tolist()
    caller = caller_binding(contract, signature, job)
    return dict(caller=caller, settings=contract['settings'][predictor],
                environment=contract['runtime'][predictor], train_count=caller['train_count'],
                validation_count=contract['config']['validation_samples'],
                train_subject_ids=sorted(contract['data']['train_subjects']),
                validation_subject_ids=subjects, validation_source_indices=indices)


def _protected_records(root, parent):
    old_output = root / LEGACY_OUTPUT
    protected, _ = split_jobs(parent['contract']['jobs'])
    records = []
    for job in protected:
        directory = old_output / 'runs' / job['predictor'] / job['arm']
        expected = _legacy_binding(root, parent['contract'], parent['signature'], job)
        _require(_read(directory / 'job.json')['binding'] == expected, 'Protected registration changed')
        report = verify_completed(directory, expected)
        # Existing final metrics are checked, never rebound to the new signature.
        _require((directory / 'final_metrics.json').exists(), 'Protected metrics are missing')
        result = base.score_job(root, old_output, parent['contract'], job, report)
        files = ('job.json', 'report.json', 'final_metrics.json', *report['artifact_sha256'])
        records.append(dict(job=job, binding=expected, result=result,
            artifact_sha256={(directory / name).relative_to(root).as_posix(): _sha(directory / name)
                             for name in files}))
    return records


def _safe_reset_path(root, arm):
    _require(arm in RESET_ARMS, 'Only explicitly reset SF arms may be removed')
    project = Path(root).resolve()
    expected = project / LEGACY_OUTPUT / 'runs' / 'sf_raw' / arm
    # Reject links/junctions in every existing component before resolving/deleting.
    for path in (expected, *expected.parents):
        if path == project:
            break
        _require(not path.is_symlink() and not path.is_junction(), 'Reset path contains a link or junction')
    _require(expected.resolve() == expected and expected.is_relative_to(project), 'Reset escaped project')
    if expected.exists():
        _require(expected.is_dir(), 'Reset target is not a job directory')
        for path in expected.rglob('*'):
            _require(path.is_file() and not path.is_symlink() and not path.is_junction(),
                     'Unexpected nested directory/link in reset job')
    return expected


def reset_inventory(root):
    inventory = []
    for arm in RESET_ARMS:
        directory = _safe_reset_path(root, arm)
        _require(directory.exists(), f'Expected original SF job missing before reset: {arm}')
        if arm == 'synthetic_g3':
            _require({p.name for p in directory.iterdir()} == {'job.json'},
                     'G3 has saved training state; this revision only resets its unstarted registration')
        else:
            _require((directory / 'report.json').exists(), 'Expected completed SF job is missing')
        inventory.append(dict(arm=arm, path=directory.relative_to(root).as_posix(),
            files={p.name: dict(sha256=_sha(p), size_bytes=p.stat().st_size)
                   for p in sorted(directory.iterdir())}))
    return inventory


def apply_reset(root, inventory):
    """Crash-resumable deletion of exactly the inventory recorded before removal."""
    _require([r['arm'] for r in inventory] == list(RESET_ARMS), 'Reset inventory changed')
    for record in inventory:
        directory = _safe_reset_path(root, record['arm'])
        _require(directory.relative_to(root).as_posix() == record['path'], 'Reset path differs from intent')
        if not directory.exists():
            continue
        for path in directory.iterdir():
            info = record['files'].get(path.name)
            _require(info is not None and path.stat().st_size == info['size_bytes']
                     and _sha(path) == info['sha256'], 'Reset file changed after migration was prepared')
        # The final resolved absolute path was checked above against the exact
        # authorized old SF job; no computed broader directory is ever removed.
        shutil.rmtree(directory)


def _verify_preserved(root, contract):
    for record in contract['preserved']:
        for relative, digest in record['artifact_sha256'].items():
            _require(_sha(base._path(root, relative)) == digest, f'Preserved output changed: {relative}')
        job = record['job']
        verify_completed(root / LEGACY_OUTPUT / 'runs' / job['predictor'] / job['arm'], record['binding'])


def _snapshot(root, output, contract):
    for relative, digest in contract['revision_code_sha256'].items():
        target = output / 'source_snapshot' / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, target)
        _require(_sha(target) == digest, 'Revision source snapshot changed')


def _write_report(output, contract, new_results):
    results = [record['result'] for record in contract['preserved']] + new_results
    base.write_comparison(output, contract['base']['baselines'], results)
    note = ('\nSF policy revision: 12 synthetic-data arms have minimum_epochs=30; '
            'patience=10 is first eligible at epoch30. The global best checkpoint may precede epoch30. '
            'The preserved SF real_duplicate and historical real-only reference retain their original '
            'stopping policy. These stopping budgets are not identical. '
            'Fourteen previous utility jobs are preserved; this revision trains25 jobs.\n')
    report = output / 'report.md'
    base._atomic_text(report, report.read_text(encoding='utf-8') + note)
    return results


def _prepare_locked(root):
    old_output, output = root / LEGACY_OUTPUT, root / OUTPUT
    parent_path = old_output / 'manifest.json'
    parent = _read(parent_path)
    _require(parent['signature'] == _signature(parent['contract']), 'Invalid parent manifest signature')
    _require(not (old_output / 'summary.json').exists(), 'Parent unexpectedly completed; reset needs review')
    _require(parent['contract']['cooling']['enabled'] is True, 'Parent hourly-rest policy changed')
    for relative, digest in parent['contract']['code_sha256'].items():
        _require(_sha(old_output / 'source_snapshot' / relative) == digest, 'Parent source snapshot changed')
    current = base.preflight(root, hourly_rest=True)
    compare_parent_contracts(parent['contract'], current)
    code = {relative: _sha(root / relative) for relative in (*current['code_sha256'], *REVISION_CODE)}
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        manifest = _read(manifest_path)
        contract = manifest['contract']
        _require(manifest['signature'] == _signature(contract)
                 and contract['base'] == current and contract['revision_id'] == REVISION_ID
                 and contract['parent_manifest_sha256'] == _sha(parent_path)
                 and contract['revision_code_sha256'] == code, 'Revision code/data contract changed')
    else:
        _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Unbound revision output exists')
        records = _protected_records(root, parent)
        inventory = reset_inventory(root)
        _, fresh = split_jobs(current['jobs'])
        # Reject unexpected additional legacy runs before discarding any data.
        expected_dirs = {(r['job']['predictor'], r['job']['arm']) for r in records}
        expected_dirs |= {('sf_raw', arm) for arm in RESET_ARMS}
        actual_dirs = {(p.parent.name, p.name) for p in (old_output / 'runs').glob('*/*') if p.is_dir()}
        _require(actual_dirs == expected_dirs, 'Unexpected old training output; refusing reset')
        job_settings = {}
        for job in fresh:
            settings = current['settings'][job['predictor']]
            if job['predictor'] == 'sf_raw':
                settings = with_minimum_epochs(settings, 30, arm=job['arm'])
            job_settings[f"{job['predictor']}/{job['arm']}"] = settings
        contract = dict(revision_id=REVISION_ID, base=current,
            parent_manifest_sha256=_sha(parent_path), parent_signature=parent['signature'],
            preserved=records, jobs=fresh, job_settings=job_settings, reset_inventory=inventory,
            revision_code_sha256=code, inherited_cooling=_read(old_output / 'cooling.json'))
        # This immutable intent is persisted before the first destructive action.
        manifest = dict(signature=_signature(contract), contract=contract, created_at_utc=_utc())
        atomic_json(manifest_path, manifest)
    _verify_preserved(root, contract)
    _snapshot(root, output, contract)
    if not (output / 'prepared.json').exists():
        audit = output / 'reset_audit'
        audit.mkdir(exist_ok=True)
        for record in contract['reset_inventory']:
            source = root / record['path']
            for name, info in record['files'].items():
                if name.endswith('.json') and (source / name).exists():
                    target = audit / record['arm'] / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        shutil.copy2(source / name, target)
                    _require(_sha(target) == info['sha256'], 'Reset audit metadata changed')
        for name in ('comparison.csv', 'report.md', 'progress.json'):
            target = audit / f'parent_{name}'
            if not target.exists():
                shutil.copy2(old_output / name, target)
        apply_reset(root, contract['reset_inventory'])
        if not (output / 'cooling.json').exists():
            atomic_json(output / 'cooling.json', contract['inherited_cooling'])
        atomic_json(output / 'baselines.json', current['baselines'])
        atomic_json(output / 'selection.json', current['selection'])
        atomic_json(output / 'queue_plan.json', dict(signature=manifest['signature'],
            preserved_jobs=[r['job'] for r in contract['preserved']], jobs=contract['jobs'],
            job_settings=contract['job_settings']))
        kept = [r['result'] for r in contract['preserved']]
        base.write_comparison(old_output, current['baselines'], kept)
        atomic_json(old_output / 'progress.json', dict(status='superseded_by_sf_min30_revision',
            completed=14, total=39, revision_output=OUTPUT, invalidated=['sf_raw/synthetic_g1',
            'sf_raw/synthetic_g2'], registration_reset='sf_raw/synthetic_g3', **base.FLAGS))
        _write_report(output, contract, [])
        atomic_json(output / 'progress.json', dict(status='prepared', preserved=14,
            newly_completed=0, remaining=25, next_job=contract['jobs'][0], **base.FLAGS))
        atomic_json(output / 'prepared.json', dict(status='prepared', signature=manifest['signature'],
            preserved_completed_jobs=14, remaining_training_jobs=25, reset_completed_jobs=2,
            minimum_epochs_sf=30, training_steps=0, models_constructed=0, **base.FLAGS))
    else:
        _require(_read(output / 'prepared.json')['signature'] == manifest['signature'], 'Prepared receipt changed')
        _require(all(not _safe_reset_path(root, arm).exists() for arm in RESET_ARMS),
                 'Invalidated original SF output unexpectedly reappeared')
    return manifest


def prepare(root):
    """Apply the authorized reset without constructing or training any model."""
    root = Path(root).resolve()
    with _queue_lock(root / LEGACY_OUTPUT), _queue_lock(root / OUTPUT):
        manifest = _prepare_locked(root)
        return _read(root / OUTPUT / 'prepared.json')


def run(root):
    root = Path(root).resolve()
    output = root / OUTPUT
    with _queue_lock(root / LEGACY_OUTPUT), _queue_lock(output):
        manifest = _prepare_locked(root)
        contract, signature = manifest['contract'], manifest['signature']
        current = contract['base']
        if (output / 'summary.json').exists():
            summary = _read(output / 'summary.json')
            _require(summary['signature'] == signature and summary['status'] == 'completed'
                     and summary['new_training_jobs_completed'] == 25, 'Revision completion differs')
            for relative, digest in summary['artifact_sha256'].items():
                _require(_sha(base._path(root, relative)) == digest, 'Completed revision output changed')
            print('All 25 revision jobs and 14 preserved jobs are complete and verified.', flush=True)
            return summary
        sizes = dict(sf_raw=12*1024**2, tcnet_no_tcn=560*1024**2)
        remaining = sum(sizes[j['predictor']] for j in contract['jobs']
                        if not (output / 'runs' / j['predictor'] / j['arm'] / 'report.json').exists())
        _require(shutil.disk_usage(output).free >= remaining + 6*1024**3,
                 'Insufficient free space for remaining weights and temporary checkpoint')
        cooling = CoolingBudget(output / 'cooling.json', work_seconds=3600, rest_seconds=600)
        train = validation = None
        banks, results = {}, []
        active = None
        began = time.monotonic()
        try:
            data = current['data']
            train = base.load_development_split(data['archive_path'], root / data['split_dir'], 'train')
            validation = base.load_development_split(data['archive_path'], root / data['split_dir'], 'validation')
            conditions = base._conditions(root / current['config']['bank_root'])
            for bank in current['banks']:
                banks[bank['generator']] = np.load(root / bank['eeg_path'], mmap_mode='r', allow_pickle=False)
            for number, job in enumerate(contract['jobs'], 1):
                active = job
                key = f"{job['predictor']}/{job['arm']}"
                print(f'Revision job {number}/25: {key}', flush=True)
                cooling.check()
                atomic_json(output / 'progress.json', dict(status='running', active_job=job,
                    preserved=14, newly_completed=len(results), remaining=25-len(results), **base.FLAGS))
                view = base.UtilityDataset(train, banks, conditions, job['arm'], current['selection'])
                report = run_job(predictor=job['predictor'], train_data=view, validation_data=validation,
                    destination=output / 'runs' / job['predictor'] / job['arm'],
                    settings=contract['job_settings'][key], binding=caller_binding(current, signature, job),
                    asset_dir=root / 'assets/research_routes/vit_base_patch16_224', cooling=cooling)
                result = base.score_job(root, output, current, job, report)
                results.append(result)
                _write_report(output, contract, results)
            cooling.finish()
            artifacts = {}
            for name in ('comparison.csv', 'report.md', 'baselines.json', 'selection.json', 'queue_plan.json'):
                artifacts[(output / name).relative_to(root).as_posix()] = _sha(output / name)
            for record in contract['preserved']:
                artifacts.update(record['artifact_sha256'])
            for job in contract['jobs']:
                directory = output / 'runs' / job['predictor'] / job['arm']
                report = _read(directory / 'report.json')
                for name in (*report['artifact_sha256'], 'report.json', 'final_metrics.json'):
                    artifacts[(directory / name).relative_to(root).as_posix()] = _sha(directory / name)
            summary = dict(status='completed', signature=signature, new_training_jobs_completed=25,
                preserved_utility_jobs=14, total_utility_jobs=39, baseline_results_reused=3,
                comparison_rows=42, results=[r['result'] for r in contract['preserved']] + results,
                current_invocation_seconds=time.monotonic()-began, completed_at_utc=_utc(),
                cooling=cooling.snapshot(), artifact_sha256=artifacts, **base.FLAGS)
            atomic_json(output / 'summary.json', summary)
            atomic_json(output / 'progress.json', dict(status='completed', preserved=14,
                newly_completed=25, remaining=0, **base.FLAGS))
            print(f'Completed SF policy revision: {output / "report.md"}', flush=True)
            return summary
        except BaseException as error:
            atomic_json(output / 'progress.json', dict(
                status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                active_job=active, preserved=14, newly_completed=len(results),
                remaining=25-len(results), error=f'{type(error).__name__}: {error}', **base.FLAGS))
            raise
        finally:
            cooling.finish()
            if train is not None:
                train.close()
            if validation is not None:
                validation.close()
            for bank in banks.values():
                bank._mmap.close()
