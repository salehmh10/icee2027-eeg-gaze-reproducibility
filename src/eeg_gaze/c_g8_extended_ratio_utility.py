"""Eight G8-memory 40/50-percent jobs in an isolated, resumable output."""
from pathlib import Path
import shutil
import time

import numpy as np

from . import c_g8_ratio_utility as historical
from . import c_g8_extended_ratio_training as engine
from . import c_g5_predictor_utility as scoring
from . import c_predictor_utility as legacy
from .c_g8_extended_ratio_data import (
    COUNT, GENERATOR, PREDICTORS, G8ExtendedRatioDataset, arm_specs,
    extend_selections, jobs_in_order,
)
from .c_g6_predictor_utility import write_comparison
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_ratio_data import load_real_metadata
from .development_data import load_development_split
from .research_final_metrics import score_final_prediction

CONFIG = 'configs/c_g8_extended_ratio_utility_v1.json'
OUTPUT = 'artifacts/c_g8_extended_ratio_utility_v1'
CODE = (CONFIG, 'scripts/c_45_train_g8_extended_ratios.py',
        'src/eeg_gaze/c_g8_extended_ratio_utility.py',
        'src/eeg_gaze/c_g8_extended_ratio_data.py',
        'src/eeg_gaze/c_g8_extended_ratio_training.py')
FLAGS = historical.FLAGS


def _completed_references(root, base, bind):
    """Read and verify prior results; never run any historical training queue."""
    rows, timing = [], []
    for output, expected_signature, jobs in (
        (historical.parent.OUTPUT, base['parent_signature'], base['parent_jobs']),
        (historical.OUTPUT, _signature(base), base['jobs']),
    ):
        manifest = _read(root/output/'manifest.json')
        summary = _read(root/output/'summary.json')
        _require(manifest['signature'] == _signature(manifest['contract'])
                 == summary['signature'] == expected_signature
                 and summary['status'] == 'completed', 'Historical G8 completion/binding differs')
        expected = {(j['predictor'], j['arm']) for j in jobs}
        results = summary['results']
        _require(len(results) == len(expected)
                 and {(r['predictor'], r['arm']) for r in results} == expected,
                 'Historical G8 results are missing or duplicated')
        for row in results:
            path = row['report_path']
            bind(path, row['training_report_sha256'])
            report = _read(root/path)
            caller = report['binding']['caller']
            _require(report['status'] == 'completed' and report['training_finished'] is True
                     and caller['signature'] == expected_signature
                     and caller['predictor'] == row['predictor'] and caller['arm'] == row['arm']
                     and caller['validation_binding'] == base['validation_binding']
                     and report['binding']['train_count'] == COUNT
                     and report['binding']['validation_count'] == 3009,
                     'Historical G8 training report differs')
            prediction = (Path(path).parent/'validation_predictions.npz').as_posix()
            bind(prediction, row['prediction_sha256'])
            _require(report['artifact_sha256']['validation_predictions.npz'] == row['prediction_sha256'],
                     'Historical G8 prediction certificate differs')
            with np.load(root/prediction, allow_pickle=False) as saved, np.load(
                    root/base['baselines'][row['predictor']]['prediction_path'], allow_pickle=False) as real:
                _require(all(np.array_equal(saved[k], real[k]) for k in
                             ('targets_xy', 'subject_ids', 'source_indices')),
                         'Historical G8 validation alignment differs')
                metrics = score_final_prediction(saved['predicted_xy'], saved['targets_xy'],
                    saved['subject_ids'].tolist(), pixels_per_mm=2., geometry=base['geometry'])
            legacy._same_metrics(metrics, report['metrics'])
            legacy._same_metrics(metrics, row['metrics'])
            rows.append(dict(row, status='reused', training_steps_this_run=0))
            if row['arm'].startswith('mixed_'):
                timing.append(dict(predictor=row['predictor'], arm=row['arm'],
                    total_active_seconds=report['epoch_active_seconds'], epochs=report['epoch'],
                    report_path=path))
    _require(len(rows) == 16 and len(timing) == 12, 'Expected sixteen completed G8 results')
    return rows, timing


def estimate(timing):
    """Extrapolate from completed G8 jobs, including the latest 30% mixtures."""
    by_predictor = []
    for p in PREDICTORS:
        source = [r for r in timing if r['predictor'] == p]
        _require(len(source) == 3 and all(r['total_active_seconds'] > 0 for r in source),
                 'Expected three completed G8 mixture timing sources per predictor')
        seconds = [r['total_active_seconds'] for r in source]
        latest = next(r for r in source if r['arm'] == f'mixed_r30_{GENERATOR}')
        by_predictor.append(dict(predictor=p, new_jobs=2,
            nominal_active_minutes=2*latest['total_active_seconds']/60,
            active_minutes_range=[2*min(seconds)*.85/60, 2*max(seconds)*1.4/60]))
    nominal = sum(r['nominal_active_minutes'] for r in by_predictor)
    bounds = [sum(r['active_minutes_range'][i] for r in by_predictor) for i in (0, 1)]
    return dict(new_jobs=8, by_predictor=by_predictor, nominal_active_minutes=nominal,
        active_minutes_range=bounds, nominal_elapsed_minutes=nominal*7/6+5,
        elapsed_minutes_range=[bounds[0]*7/6+3, bounds[1]*7/6+10],
        scope='All eight new jobs from the beginning; not an upper bound or remaining-time guarantee',
        includes='Historical G8 active times, approximate hourly cooling, startup/I/O allowance',
        caveat='New fractions can stop at different epochs; device speed and inherited cooling may differ')


def preflight(root):
    root = Path(root).resolve()
    config = _read(root/CONFIG)
    _require(config['schema_version'] == 1 and config['new_jobs'] == 8
             and config['previous_g8_jobs'] == 16 and config['seed'] == 11
             and config['predictors'] == list(PREDICTORS)
             and config['arms_in_order'] == [a['id'] for a in arm_specs()]
             and config['samples_per_arm'] == COUNT and config['validation_samples'] == 3009
             and config['output_root'] == OUTPUT and config['parent_output'] == historical.OUTPUT
             and config['work_seconds'] == 3600 and config['rest_seconds'] == 600
             and config['test_evaluation'] is False and config['calibration'] is False,
             'Expected exactly eight G8-memory 40/50-percent jobs')
    base = historical.preflight(root, hourly_rest=True)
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

    for relative, digest in config['frozen_inputs_sha256'].items():
        bind(relative, digest)
    for relative in CODE:
        bind(relative)
    references, timing = _completed_references(root, base, bind)
    train = None
    try:
        data = base['data']
        train = load_development_split(data['archive_path'], root/data['split_dir'], 'train')
        metadata = load_real_metadata(root, train)
        conditions = legacy._conditions(root/historical.parent.BANK_ROOT)
        selection = extend_selections(metadata, conditions, base['selection'])
    finally:
        if train is not None:
            train.close()
    settings = {p: engine.settings_for(p, root) for p in PREDICTORS}
    _require(settings == base['settings']
             and {p: engine.runtime(settings[p]) for p in PREDICTORS} == base['runtime'],
             'Extended ratios must preserve predictor settings and runtime')
    return dict(schema_version=1, config=config, parent_signature=_signature(base),
        banks=base['banks'], bank_signature=base['bank_signature'], integrity=base['integrity'],
        baselines=base['baselines'], references=references, data=base['data'],
        source_archive_sha256=base['source_archive_sha256'], historical_selection=base['selection'],
        selection=selection, selection_sha256=_signature(selection), settings=settings,
        runtime=base['runtime'], geometry=base['geometry'], validation_binding=base['validation_binding'],
        arms=arm_specs(), jobs=jobs_in_order(), estimate=estimate(timing), timing_sources=timing,
        cooling=base['cooling'], cooling_path=base['cooling_path'], consumed_sha256=consumed,
        code_sha256={p: d for p, d in consumed.items() if p.startswith(('src/', 'scripts/', 'configs/'))},
        **FLAGS)


def disk_requirement(root, contract):
    sizes = dict(pyramidal_cnn=20*1024**2, sf_raw=12*1024**2,
                 tcnet_no_tcn=560*1024**2, population_readout=4*1024**2)
    remaining = sum(sizes[j['predictor']] for j in contract['jobs']
        if not (Path(root)/OUTPUT/'runs'/j['predictor']/j['arm']/'report.json').exists())
    free, reserve = shutil.disk_usage(root).free, 6*1024**3
    return dict(free_bytes=free, remaining_selected_weight_budget=remaining,
        reserve_bytes=reserve, required_free_bytes=remaining+reserve, sufficient=free >= remaining+reserve)


def _check_existing(root, contract):
    path = Path(root)/OUTPUT/'manifest.json'
    if path.exists():
        saved = _read(path)
        _require(saved['contract'] == contract and saved['signature'] == _signature(contract),
                 'Existing extended-ratio contract changed; preserve output and use the identical command')


def readiness(root):
    contract = preflight(root)
    _check_existing(root, contract)
    disk = disk_requirement(root, contract)
    return dict(status='ready' if disk['sufficient'] else 'needs_disk_space', new_training_jobs=8,
        previous_g8_jobs_preserved=16, jobs_in_order=contract['jobs'], arms=contract['arms'],
        estimate=contract['estimate'], disk=disk, output=str(Path(root)/OUTPUT),
        validation_samples=3009, validation_role='real_outer_validation',
        training_steps=0, models_constructed=0, real_eeg_rows_read=0,
        generator_inference=False, **FLAGS)


def _run_locked(root, contract):
    output, signature = root/OUTPUT, _signature(contract)
    _check_existing(root, contract)
    if (output/'summary.json').exists():
        saved = _read(output/'summary.json')
        _require(saved['status'] == 'completed' and saved['signature'] == signature
                 and saved['new_training_jobs_completed'] == 8, 'Invalid extended completion')
        for relative, digest in saved['artifact_sha256'].items():
            _require(_sha(legacy._path(output, relative)) == digest, 'Completed extended artifact changed')
        print('All eight new jobs are complete and verified; no retraining.', flush=True)
        return saved
    _require(disk_requirement(root, contract)['sufficient'], 'Insufficient space for remaining jobs')
    if not (output/'manifest.json').exists():
        _require({p.name for p in output.iterdir()} == {'queue.lock'}, 'Unbound extended output exists')
        atomic_json(output/'manifest.json', dict(signature=signature, contract=contract, created_at_utc=_utc()))
    for relative, digest in contract['code_sha256'].items():
        target = output/'source_snapshot'/relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/relative, target)
        _require(_sha(target) == digest, 'Extended source snapshot changed')
    for name in ('selection', 'baselines', 'references', 'estimate'):
        atomic_json(output/(name+'.json'), contract[name])
    atomic_json(output/'queue_plan.json', dict(signature=signature, jobs=contract['jobs'], arms=contract['arms']))
    cooling = CoolingBudget(root/contract['cooling_path'], work_seconds=3600, rest_seconds=600)
    train = validation = bank = None
    results, active = [], None
    began = time.monotonic()
    try:
        data = contract['data']
        train = load_development_split(data['archive_path'], root/data['split_dir'], 'train')
        validation = load_development_split(data['archive_path'], root/data['split_dir'], 'validation')
        metadata = load_real_metadata(root, train)
        conditions = legacy._conditions(root/historical.parent.BANK_ROOT)
        bank = np.load(root/contract['banks'][0]['eeg_path'], mmap_mode='r', allow_pickle=False)
        for number, job in enumerate(contract['jobs'], 1):
            active = job
            print(f'New job {number}/8: {job["predictor"]} / {job["arm"]}', flush=True)
            cooling.check()
            atomic_json(output/'progress.json', dict(status='running', active_job=job,
                completed=len(results), total=8, updated_at_utc=_utc(), **FLAGS))
            view = G8ExtendedRatioDataset(train, {GENERATOR: bank}, conditions, job['arm'],
                contract['selection'], metadata, contract['historical_selection'])
            binding = dict(signature=signature, predictor=job['predictor'], arm=job['arm'], seed=11,
                selection_sha256=contract['selection_sha256'], validation_binding=contract['validation_binding'],
                train_count=len(view), source_archive_sha256=contract['source_archive_sha256'])
            report = engine.run_job(predictor=job['predictor'], train_data=view, validation_data=validation,
                destination=output/'runs'/job['predictor']/job['arm'], settings=contract['settings'][job['predictor']],
                binding=binding, asset_dir=root/'assets/research_routes/vit_base_patch16_224', cooling=cooling)
            results.append(scoring.score_job(root, output, contract, job, report))
            write_comparison(output, contract, results)
        cooling.finish()
        artifacts = {name: _sha(output/name) for name in
            ('selection.json', 'baselines.json', 'references.json', 'estimate.json', 'queue_plan.json', 'comparison.csv')}
        for job in contract['jobs']:
            directory = output/'runs'/job['predictor']/job['arm']
            report = _read(directory/'report.json')
            for name, digest in report['artifact_sha256'].items():
                artifacts[(directory/name).relative_to(output).as_posix()] = digest
            for name in ('job.json', 'report.json', 'final_metrics.json'):
                artifacts[(directory/name).relative_to(output).as_posix()] = _sha(directory/name)
        result = dict(status='completed', signature=signature, new_training_jobs_completed=8,
            previous_g8_jobs_preserved=16, combined_g8_jobs=24, comparison_rows=28, results=results,
            validation_samples=3009, validation_role='real_outer_validation', completed_at_utc=_utc(),
            current_invocation_seconds=time.monotonic()-began, cooling=cooling.snapshot(),
            artifact_sha256=artifacts, **FLAGS)
        atomic_json(output/'summary.json', result)
        atomic_json(output/'progress.json', dict(status='completed', completed=8, total=8, **FLAGS))
        print('All eight new G8 jobs finished:', output/'comparison.csv', flush=True)
        return result
    except BaseException as error:
        atomic_json(output/'progress.json', dict(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
            active_job=active, completed=len(results), total=8, error=f'{type(error).__name__}: {error}',
            updated_at_utc=_utc(), **FLAGS))
        raise
    finally:
        cooling.finish()
        for split in (train, validation):
            if split is not None:
                split.close()
        if bank is not None:
            bank._mmap.close()


def run(root):
    root = Path(root).resolve()
    # Shared cooling and bank usage are exclusive with both historical queues.
    with _queue_lock(root/historical.parent.OUTPUT), _queue_lock(root/historical.OUTPUT), _queue_lock(root/OUTPUT):
        return _run_locked(root, preflight(root))
