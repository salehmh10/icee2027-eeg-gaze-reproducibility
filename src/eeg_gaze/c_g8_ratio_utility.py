"""Append twelve historical G8 memory mixtures to the unchanged four-job queue.

The first phase retains its original contract, checkpoints and output. Ratios
use a separate output, the exact historical row selections, and shared cooling.
"""
import os
from pathlib import Path
import shutil
import time

import numpy as np

from . import c_g8_predictor_utility as parent
from . import c_g8_ratio_training as engine
from . import c_g5_predictor_utility as previous
from . import c_predictor_utility as legacy
from .c_g8_ratio_data import PREDICTORS, GENERATOR, COUNT, G8RatioDataset, arm_specs, jobs_in_order
from .c_g6_predictor_utility import write_comparison
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_ratio_data import load_real_metadata
from .development_data import load_development_split
from .research_final_metrics import score_final_prediction

CONFIG = 'configs/c_g8_ratio_utility_v1.json'
OUTPUT = 'artifacts/c_g8_ratio_utility_v1'
CODE = (CONFIG, 'scripts/c_41_train_g8_all_predictors.py',
        'src/eeg_gaze/c_g8_ratio_utility.py', 'src/eeg_gaze/c_g8_ratio_data.py',
        'src/eeg_gaze/c_g8_ratio_training.py')
FLAGS = parent.FLAGS


def shared_cooling_path(root):
    return Path(root)/parent.OUTPUT/'cooling.json'


def _check_parent_binding(root, base):
    """Optional before phase one; never bind changing progress or completion files."""
    signature = _signature(base)
    path = Path(root)/parent.OUTPUT/'manifest.json'
    if path.exists():
        saved = _read(path)
        _require(saved['signature'] == signature and saved['contract'] == base,
                 'Original four-job binding changed; preserve it and use the identical cooling option')
    return signature


def _extra_references(root, base, bind):
    historical = _read(root/parent.PARENT/'manifest.json')['contract']
    completed = _read(root/parent.PARENT/'summary.json')
    rows = [r for r in completed['results'] if r['arm'].startswith('mixed_')]
    rows += [r for r in historical['references'] if r['arm'] in ('real_only_r10', 'real_only_r20', 'real_only_r30')]
    expected = {(p, arm) for p in PREDICTORS for arm in
                ('mixed_r10_g6_epoch030', 'mixed_r20_g6_epoch030', 'mixed_r30_g6_epoch030',
                 'real_only_r10', 'real_only_r20', 'real_only_r30')}
    _require(len(rows) == 24 and {(r['predictor'], r['arm']) for r in rows} == expected,
             'Missing or duplicated historical mixtures/matched real controls')
    references, timing = [], []
    for row in rows:
        path = row['report_path']
        digest = row.get('training_report_sha256', historical['consumed_sha256'].get(path))
        _require(isinstance(digest, str), 'Historical training report has no frozen checksum')
        bind(path, digest)
        report = _read(root/path)
        _require(report['status'] == 'completed'
                 and report['binding']['caller']['validation_binding'] == base['validation_binding']
                 and report['binding']['caller']['predictor'] == row['predictor']
                 and report['binding']['caller']['arm'] == row['arm'], 'Historical ratio/control identity changed')
        prediction_path = (Path(path).parent/'validation_predictions.npz').as_posix()
        bind(prediction_path, row['prediction_sha256'])
        _require(row['prediction_sha256'] == report['artifact_sha256']['validation_predictions.npz'],
                 'Historical ratio/control prediction checksum differs')
        with np.load(root/prediction_path, allow_pickle=False) as saved, np.load(
                root/base['baselines'][row['predictor']]['prediction_path'], allow_pickle=False) as baseline:
            _require(all(np.array_equal(saved[k], baseline[k]) for k in
                         ('targets_xy', 'subject_ids', 'source_indices')), 'Historical validation rows differ')
            metrics = score_final_prediction(saved['predicted_xy'], saved['targets_xy'],
                saved['subject_ids'].tolist(), pixels_per_mm=2., geometry=base['geometry'])
        legacy._same_metrics(metrics, row['metrics'])
        legacy._same_metrics(metrics, report['metrics'])
        family = previous._family(row['arm'])
        references.append(dict(row, status='reused', family=family, training_steps_this_run=0))
        if row['arm'].startswith('mixed_'):
            timing.append(dict(predictor=row['predictor'], arm=row['arm'], family=family,
                epoch_seconds=report['epoch_active_seconds'], epochs=report['epoch'], report_path=path))
    return references, timing


def preflight(root, *, hourly_rest=False):
    root = Path(root).resolve()
    config = _read(root/CONFIG)
    _require(config['schema_version'] == 1 and config['parent_output'] == parent.OUTPUT
             and config['output_root'] == OUTPUT and config['new_ratio_jobs'] == 12
             and config['combined_jobs'] == 16 and config['seed'] == 11
             and config['predictors'] == list(PREDICTORS)
             and config['arms_in_order'] == [a['id'] for a in arm_specs()]
             and config['samples_per_arm'] == COUNT and config['validation_samples'] == 3009
             and config['work_seconds'] == 3600 and config['rest_seconds'] == 600
             and config['test_evaluation'] is False and config['calibration'] is False,
             'Expected twelve historical mixtures appended to four synthetic-only jobs')
    base = parent.preflight(root, hourly_rest=hourly_rest)
    parent_signature = _check_parent_binding(root, base)
    consumed = dict(base['consumed_sha256'])

    def bind(relative, expected=None):
        path = legacy._path(root, relative)
        if relative not in consumed:
            before = path.stat()
            consumed[relative] = _sha(path)
            after = path.stat()
            _require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                     'Input changed while hashing')
        _require(expected is None or consumed[relative] == expected, f'Frozen input changed: {relative}')
        return consumed[relative]

    for relative, digest in config['parent_code_sha256'].items():
        bind(relative, digest)
    for relative in CODE:
        bind(relative)
    references, ratio_timing = _extra_references(root, base, bind)
    settings = {p: engine.settings_for(p, root) for p in PREDICTORS}
    _require(settings == base['settings'] and {p: engine.runtime(settings[p]) for p in PREDICTORS} == base['runtime'],
             'Mixture training must preserve the frozen G6/G8 predictor settings and runtime')
    arms, jobs = arm_specs(), jobs_in_order()
    estimate = previous.estimate(jobs, arms, ratio_timing, hourly_rest=hourly_rest)
    combined = previous.estimate([*base['jobs'], *jobs], [*base['arms'], *arms],
                                 [*base['timing_sources'], *ratio_timing], hourly_rest=hourly_rest)
    for value in (estimate, combined):
        value['caveat'] = 'Completed G6 jobs with identical predictor/fraction; G8 early stopping and device speed may differ. Not an upper bound.'
    combined['scope'] = 'All sixteen jobs from the beginning; not the current remaining time'
    return dict(schema_version=1, config=config, parent_output=parent.OUTPUT, parent_signature=parent_signature,
        banks=base['banks'], bank_signature=base['bank_signature'], integrity=base['integrity'],
        baselines=base['baselines'], references=[*base['references'], *references], data=base['data'],
        source_archive_sha256=base['source_archive_sha256'], selection=base['selection'],
        selection_sha256=base['selection_sha256'], settings=settings, runtime=base['runtime'], geometry=base['geometry'],
        validation_binding=base['validation_binding'], arms=arms, jobs=jobs, parent_jobs=base['jobs'],
        estimate=estimate, combined_estimate=combined, timing_sources=[*base['timing_sources'], *ratio_timing],
        cooling=base['cooling'], cooling_path=shared_cooling_path(root).relative_to(root).as_posix(),
        consumed_sha256=consumed, code_sha256={p: d for p, d in consumed.items() if p.startswith(('src/', 'scripts/', 'configs/'))},
        **FLAGS)


def disk_requirement(root, contract):
    sizes = dict(pyramidal_cnn=20*1024**2, sf_raw=12*1024**2, tcnet_no_tcn=560*1024**2, population_readout=4*1024**2)
    remaining = sum(sizes[j['predictor']] for output, jobs in
        ((parent.OUTPUT, contract['parent_jobs']), (OUTPUT, contract['jobs'])) for j in jobs
        if not (Path(root)/output/'runs'/j['predictor']/j['arm']/'report.json').exists())
    free, reserve = shutil.disk_usage(root).free, 6*1024**3
    return dict(free_bytes=free, remaining_selected_weight_budget=remaining, reserve_bytes=reserve,
                required_free_bytes=remaining+reserve, sufficient=free >= remaining+reserve)


def readiness(root, *, hourly_rest=False):
    contract = preflight(root, hourly_rest=hourly_rest)
    disk = disk_requirement(root, contract)
    path = Path(root)/OUTPUT/'manifest.json'
    if path.exists():
        saved = _read(path)
        _require(saved['signature'] == _signature(contract) and saved['contract'] == contract,
                 'Existing mixture contract changed; use the identical command')
    return dict(status='ready' if disk['sufficient'] else 'needs_disk_space', combined_jobs=16,
        preserved_synthetic_jobs=4, additional_ratio_jobs=12,
        jobs_in_order=[*contract['parent_jobs'], *contract['jobs']], arms=contract['arms'],
        combined_estimate={k: v for k, v in contract['combined_estimate'].items() if k != 'jobs'},
        ratio_estimate={k: v for k, v in contract['estimate'].items() if k != 'jobs'}, disk=disk,
        shared_cooling_path=str(shared_cooling_path(root)), output=str(Path(root)/OUTPUT),
        validation_samples=3009, validation_role='real_outer_validation',
        historical_results_reused=32, training_steps=0, models_constructed=0, real_eeg_rows_read=0, **FLAGS)


def _verify_parent_completion(root, contract):
    directory = Path(root)/parent.OUTPUT
    manifest = _read(directory/'manifest.json')
    summary = _read(directory/'summary.json')
    _require(_signature(manifest['contract']) == manifest['signature'] == summary['signature'] == contract['parent_signature']
             and summary['status'] == 'completed' and summary['new_training_jobs_completed'] == 4
             and len(summary['results']) == 4
             and [{k: row[k] for k in ('predictor', 'arm')} for row in summary['results']] == contract['parent_jobs'],
             'Finish the original four synthetic-only jobs before mixture training')
    for relative, digest in summary['artifact_sha256'].items():
        _require(_sha(legacy._path(directory, relative)) == digest, 'Preserved synthetic-only artifact changed')
    return summary


def _run_locked(root, contract):
    """Caller holds both parent and mixture locks; shared cooling is exclusive."""
    output, signature = root/OUTPUT, _signature(contract)
    synthetic = _verify_parent_completion(root, contract)
    path = output/'manifest.json'
    if path.exists():
        saved = _read(path)
        _require(saved['signature'] == signature and saved['contract'] == contract, 'Mixture contract changed')
    else:
        _require({p.name for p in output.iterdir()} == {'queue.lock'}, 'Unbound mixture output')
        atomic_json(path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
    lineage = dict(parent_signature=contract['parent_signature'],
        parent_summary_sha256=_sha(root/parent.OUTPUT/'summary.json'), results=synthetic['results'])
    if (output/'synthetic_results.json').exists():
        _require(_read(output/'synthetic_results.json') == lineage, 'Preserved synthetic-only results changed')
    if (output/'summary.json').exists():
        _require((output/'synthetic_results.json').is_file(), 'Completed mixture lineage is missing')
        saved = _read(output/'summary.json')
        _require(saved['status'] == 'completed' and saved['signature'] == signature
                 and saved['ratio_jobs_completed'] == 12 and saved['combined_jobs_completed'] == 16,
                 'Invalid mixture completion')
        for relative, digest in saved['artifact_sha256'].items():
            _require(_sha(legacy._path(output, relative)) == digest, 'Completed mixture artifact changed')
        print('All sixteen G8 jobs are complete and verified; no retraining.', flush=True)
        return saved
    disk = disk_requirement(root, contract)
    _require(disk['sufficient'], f'Need {disk["required_free_bytes"]/1e9:.2f} GB free for remaining jobs')
    for relative, digest in contract['code_sha256'].items():
        target = output/'source_snapshot'/relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name+'.copying')
            shutil.copy2(root/relative, temporary)
            _require(_sha(temporary) == digest, 'Source changed during snapshot')
            os.replace(temporary, target)
        _require(_sha(target) == digest, 'Mixture source snapshot changed')
    if not (output/'synthetic_results.json').exists():
        atomic_json(output/'synthetic_results.json', lineage)
    for name in ('selection', 'baselines', 'references', 'estimate', 'combined_estimate'):
        atomic_json(output/(name+'.json'), contract[name])
    atomic_json(output/'queue_plan.json', dict(signature=signature, parent_jobs=contract['parent_jobs'],
        jobs=contract['jobs'], arms=contract['arms']))
    cooling = CoolingBudget(shared_cooling_path(root), work_seconds=3600, rest_seconds=600) if contract['cooling']['enabled'] else None
    banks, train, validation, results, active = {}, None, None, [], None
    began = time.monotonic()
    try:
        data = contract['data']
        train = load_development_split(data['archive_path'], root/data['split_dir'], 'train')
        validation = load_development_split(data['archive_path'], root/data['split_dir'], 'validation')
        conditions = legacy._conditions(root/parent.BANK_ROOT)
        metadata = load_real_metadata(root, train)
        banks[GENERATOR] = np.load(root/contract['banks'][0]['eeg_path'], mmap_mode='r', allow_pickle=False)
        for number, job in enumerate(contract['jobs'], 1):
            active = job
            print(f'Combined job {4+number}/16: {job["predictor"]} / {job["arm"]}', flush=True)
            if cooling:
                cooling.check()
            atomic_json(output/'progress.json', dict(status='running', active_job=job, completed=len(results),
                total=12, combined_completed=4+len(results), combined_total=16, updated_at_utc=_utc(), **FLAGS))
            view = G8RatioDataset(train, banks, conditions, job['arm'], contract['selection'], metadata)
            binding = dict(signature=signature, predictor=job['predictor'], arm=job['arm'], seed=11,
                selection_sha256=contract['selection_sha256'], validation_binding=contract['validation_binding'],
                train_count=len(view), source_archive_sha256=contract['source_archive_sha256'])
            report = engine.run_job(predictor=job['predictor'], train_data=view, validation_data=validation,
                destination=output/'runs'/job['predictor']/job['arm'], settings=contract['settings'][job['predictor']],
                binding=binding, asset_dir=root/'assets/research_routes/vit_base_patch16_224', cooling=cooling)
            results.append(previous.score_job(root, output, contract, job, report))
            write_comparison(output, contract, [*synthetic['results'], *results])
        if cooling:
            cooling.finish()
        files = ['synthetic_results.json', 'selection.json', 'baselines.json', 'references.json',
                 'estimate.json', 'combined_estimate.json', 'queue_plan.json', 'comparison.csv']
        artifacts = {name: _sha(output/name) for name in files}
        for job in contract['jobs']:
            directory = output/'runs'/job['predictor']/job['arm']
            report = _read(directory/'report.json')
            for name, digest in report['artifact_sha256'].items():
                artifacts[(directory/name).relative_to(output).as_posix()] = digest
            for name in ('job.json', 'report.json', 'final_metrics.json'):
                artifacts[(directory/name).relative_to(output).as_posix()] = _sha(directory/name)
        result = dict(status='completed', signature=signature, ratio_jobs_completed=12,
            synthetic_jobs_preserved=4, combined_jobs_completed=16, historical_results_reused=32,
            comparison_rows=48, results=results, validation_samples=3009, validation_role='real_outer_validation',
            completed_at_utc=_utc(), current_invocation_seconds=time.monotonic()-began,
            cooling=cooling.snapshot() if cooling else None, artifact_sha256=artifacts, **FLAGS)
        atomic_json(output/'summary.json', result)
        atomic_json(output/'progress.json', dict(status='completed', completed=12, total=12,
            combined_completed=16, combined_total=16, **FLAGS))
        print('All sixteen G8 jobs finished:', output/'comparison.csv', flush=True)
        return result
    except BaseException as error:
        atomic_json(output/'progress.json', dict(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
            active_job=active, completed=len(results), total=12, error=f'{type(error).__name__}: {error}',
            updated_at_utc=_utc(), **FLAGS))
        raise
    finally:
        if cooling:
            cooling.finish()
        if train is not None:
            train.close()
        if validation is not None:
            validation.close()
        for array in banks.values():
            array._mmap.close()


def run_ratios(root, *, hourly_rest=False):
    root = Path(root).resolve()
    with _queue_lock(root/parent.OUTPUT), _queue_lock(root/OUTPUT):
        contract = preflight(root, hourly_rest=hourly_rest)
        return _run_locked(root, contract)


def run_all(root, *, hourly_rest=False):
    # Check the added phase before spending time on the original four jobs.
    ready = readiness(root, hourly_rest=hourly_rest)
    _require(ready['status'] == 'ready', 'Insufficient disk space for the complete sixteen-job queue')
    print('Phase 1/2: finish or reuse the original four synthetic-only G8 jobs.', flush=True)
    parent.run(root, hourly_rest=hourly_rest)
    print('Phase 2/2: twelve historical mixtures, with the shared hourly cooling clock.', flush=True)
    return run_ratios(root, hourly_rest=hourly_rest)
