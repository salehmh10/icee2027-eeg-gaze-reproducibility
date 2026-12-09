"""Four synthetic-only G8 memory predictor runs under the frozen G6 protocol.

Read-only preflight checks the completed bank and historical settings. Training
starts only through the explicit manual CLI mode. No ratio arms or test stage.
"""
from pathlib import Path
import os
import shutil
import time

import numpy as np

from . import c_predictor_utility as legacy
from . import c_population_utility as population
from . import c_g5_predictor_utility as previous
from .c_g6_predictor_utility import inspect_bank, write_comparison
from .c_g8_utility_data import PREDICTORS, GENERATOR, COUNT, G8Dataset, arm_specs, jobs_in_order
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_generator_g6_sampling import _load_conditions
from .c_ratio_data import load_real_metadata, validate_selections
from .development_data import load_development_split
from .research_final_metrics import score_final_prediction

CONFIG = 'configs/c_g8_predictor_utility_v1.json'
OUTPUT = 'artifacts/c_g8_predictor_utility_v1'
BANK_ROOT = 'artifacts/c_generator_g8_production_v1/g8_memory_epoch_032_euler_100/best_flow'
PARENT = 'artifacts/c_g6_predictor_utility_v1'
CANDIDATE = 'g8_memory_epoch_032_euler_100'
CHECKPOINT_SHA = '6c9575cb9f93db53d1f802841d589be65e95aff5eaa4902154fb6e1fc4efd768'
BANK_SHA = '117c4410f1744fa37a922cb1bb4fad3bfb22c654c7598e00415c414c832cc852'
CODE = (CONFIG, 'scripts/c_40_train_g8_predictors.py', 'scripts/c_14_train_ratios_compatible.py',
        'src/eeg_gaze/c_g8_predictor_utility.py', 'src/eeg_gaze/c_g8_utility_data.py',
        'src/eeg_gaze/c_g8_utility_training.py', 'src/eeg_gaze/c_g6_predictor_utility.py',
        'src/eeg_gaze/c_g6_utility_training.py', 'src/eeg_gaze/c_g5_predictor_utility.py',
        'src/eeg_gaze/c_generator_control.py')
FLAGS = dict(test_arrays_accessed=False, test_evaluated=False, calibration_performed=False,
             generated_samples=0, full_real_reference_retrained=False, matched_real_controls_retrained=False)


def verify_bank_contract(manifest, summary):
    """Bind the completed reviewed bank, not a new checkpoint or validation panel."""
    contract, signature = manifest['contract'], manifest['signature']
    _require(_signature(contract) == signature == summary['signature']
             and summary['status'] == summary['bank']['status'] == 'completed'
             and summary['candidate'] == contract['candidate'] == CANDIDATE
             and summary['variant'] == contract['variant'] == 'g8_memory'
             and summary['epoch'] == contract['epoch'] == 32
             and summary['mode'] == contract['mode'] == 'production'
             and summary['count'] == summary['bank']['samples'] == contract['count'] == COUNT,
             'Selected G8 memory bank is incomplete or belongs to another run')
    _require(contract['checkpoint_sha256'] == CHECKPOINT_SHA
             and contract['checkpoint_alias'] == 'best_flow.pt'
             and summary['bank']['eeg_sha256'] == summary['artifact_sha256']['bank/eeg.npy'] == BANK_SHA,
             'Selected G8 memory weights or EEG bank changed')
    identity = dict(signature=signature, candidate=CANDIDATE, variant='g8_memory', epoch=32,
                    conditions_sha256=contract['source_conditions_sha256'], checkpoint_sha256=CHECKPOINT_SHA)
    _require(summary['bank']['identity'] == identity and contract['sampling_steps'] == 100
             and contract['precision'] == 'float32' and contract['batch_size'] == 4
             and contract['sampler'] == 'flow_explicit_euler' and contract['signal_clipping'] is False
             and contract['initial_seed'] == 20261117 and contract['condition_seed'] == 20261118,
             'Selected G8 memory sampling provenance differs')
    return contract, signature


def _references(root, parent, completed, bind, baselines, validation_binding):
    references, timing = [], []
    rows = [r for r in completed['results'] if r['arm'] == 'synthetic_g6_epoch030']
    _require(len(rows) == 4 and {r['predictor'] for r in rows} == set(PREDICTORS),
             'Expected four completed G6 synthetic-only references')
    for row in rows:
        path = row['report_path']
        bind(path, row['training_report_sha256'])
        report = _read(root/path)
        _require(report['status'] == 'completed'
                 and report['binding']['caller']['validation_binding'] == validation_binding
                 and report['binding']['caller']['predictor'] == row['predictor']
                 and report['binding']['caller']['arm'] == row['arm'], 'G6 reference identity differs')
        prediction_path = (Path(path).parent/'validation_predictions.npz').as_posix()
        bind(prediction_path, row['prediction_sha256'])
        _require(row['prediction_sha256'] == report['artifact_sha256']['validation_predictions.npz'],
                 'G6 reference prediction checksum differs')
        with np.load(root/prediction_path, allow_pickle=False) as values, np.load(
                root/baselines[row['predictor']]['prediction_path'], allow_pickle=False) as baseline:
            _require(all(np.array_equal(values[k], baseline[k]) for k in
                         ('targets_xy', 'subject_ids', 'source_indices')), 'Historical validation rows differ')
            metrics = score_final_prediction(values['predicted_xy'], values['targets_xy'],
                values['subject_ids'].tolist(), pixels_per_mm=2., geometry=parent['geometry'])
        legacy._same_metrics(metrics, row['metrics'])
        legacy._same_metrics(metrics, report['metrics'])
        references.append(dict(row, status='reused', family='synthetic', training_steps_this_run=0))
        timing.append(dict(predictor=row['predictor'], arm=row['arm'], family='synthetic',
            epoch_seconds=report['epoch_active_seconds'], epochs=report['epoch'], report_path=path))
    return references, timing


def preflight(root, *, hourly_rest=False):
    root = Path(root).resolve()
    config = _read(root/CONFIG)
    _require(config['schema_version'] == 1 and config['predictors'] == list(PREDICTORS)
             and config['arms_in_order'] == [a['id'] for a in arm_specs()] and config['new_jobs'] == 4
             and config['seed'] == 11 and config['bank_root'] == BANK_ROOT
             and config['bank_epoch'] == 32 and config['bank_candidate'] == CANDIDATE
             and config['samples_per_arm'] == COUNT and config['validation_samples'] == 3009
             and config['output_root'] == OUTPUT and config['reference_source']['root'] == PARENT
             and config['work_seconds'] == 3600 and config['rest_seconds'] == 600
             and config['test_evaluation'] is False and config['calibration'] is False,
             'Expected exactly four synthetic-only G8 memory predictor jobs')
    consumed = {}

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

    for name in ('manifest', 'summary'):
        bind(f'{PARENT}/{name}.json', config['reference_source'][name+'_sha256'])
    parent_manifest, parent_summary = [_read(root/PARENT/(n+'.json')) for n in ('manifest', 'summary')]
    old = parent_manifest['contract']
    _require(parent_summary['status'] == 'completed' and parent_summary['new_training_jobs_completed'] == 16
             and parent_summary['signature'] == parent_manifest['signature'] == _signature(old),
             'Completed G6 protocol reference changed')
    # Retain numerical code, split, settings and external image initializer.
    # Historical synthetic EEG banks and selected predictor weights are unnecessary.
    for path, digest in old['consumed_sha256'].items():
        if path.startswith(('src/', 'scripts/', 'configs/', 'assets/', 'provenance/', 'requirements',
                            'artifacts/a0_20261022/', 'artifacts/c_generator_split_v1/',
                            'artifacts/c_generator_normalization_v1/')):
            bind(path, digest)
    for path in CODE:
        bind(path)
    for path, digest in config['bank_metadata_sha256'].items():
        bind(path, digest)
    manifest, summary = [_read(root/BANK_ROOT/(n+'.json')) for n in ('manifest', 'summary')]
    bc, bs = verify_bank_contract(manifest, summary)
    _require(bc['training_contract']['source_archive_sha256'] == old['source_archive_sha256']
             and bc['training_contract']['normalization_sha256'] ==
                 consumed['artifacts/c_generator_normalization_v1/normalization.json'],
             'G8 source archive or normalization differs from G6')
    for name in ('conditions.json', 'conditions.npz', 'dataset.json', 'bank/result.json', 'bank/bank.json'):
        bind(f'{BANK_ROOT}/{name}', summary['artifact_sha256'][name])
    labels = _read(root/BANK_ROOT/'conditions.json')
    _require(labels['identity'] == dict(signature=bs, role='inner_train_conditions')
             and labels['sha256'] == consumed[f'{BANK_ROOT}/conditions.npz'] == bc['source_conditions_sha256'],
             'G8 bank condition identity changed')
    print('Checking completed G8 memory bank: 13793 original-unit windows and chunk journal...', flush=True)
    integrity = inspect_bank(root/BANK_ROOT/'bank', summary['bank']['identity'])
    consumed[f'{BANK_ROOT}/bank/eeg.npy'] = integrity['eeg_sha256']
    _require(integrity['eeg_sha256'] == BANK_SHA and summary['bank'] == _read(root/BANK_ROOT/'bank/result.json'),
             'G8 bank completion summaries disagree')
    bind(bc['source_conditions'], bc['source_conditions_sha256'])
    source, _, no_real = _load_conditions(root, bc)
    conditions = legacy._conditions(root/BANK_ROOT)
    _require(no_real is None and set(conditions) == set(source)
             and all(np.array_equal(conditions[k], source[k]) for k in conditions), 'G8 TRAIN conditions differ')
    previous_conditions = old['config']['bank_root']+'/conditions.npz'
    bind(previous_conditions, old['consumed_sha256'][previous_conditions])
    with np.load(root/previous_conditions, allow_pickle=False) as historical:
        _require(set(historical.files) == set(conditions)
                 and all(np.array_equal(historical[k], conditions[k]) for k in conditions),
                 'G6 and G8 condition order/continuous gaze differ')

    train = validation = None
    data = old['data']
    try:
        print('Checking unchanged real TRAIN metadata and 3009-case real VALIDATION...', flush=True)
        train = load_development_split(data['archive_path'], root/data['split_dir'], 'train')
        validation = load_development_split(data['archive_path'], root/data['split_dir'], 'validation')
        _require(len(train) == COUNT and len(validation) == 3009
                 and not set(train.subject_ids) & set(validation.subject_ids), 'Outer split changed')
        baselines, current_data = legacy._baseline_members(root, _read(root/legacy.CONFIG), bind, train, validation)
        more, population_data = population._baseline_members(root, _read(root/population.CONFIG), bind, train, validation)
        baselines.update(more)
        _require(current_data == population_data == data and baselines == old['baselines'],
                 'Reused full-real baselines changed')
        validation_binding = _signature(dict(indices=validation.indices.tolist(), subjects=list(validation.subject_ids)))
        _require(validation_binding == old['validation_binding'], 'Real validation alignment changed')
        metadata = load_real_metadata(root, train)
        validate_selections(metadata, conditions, old['selection'])
    finally:
        if train is not None:
            train.close()
        if validation is not None:
            validation.close()
    from .c_g8_utility_training import settings_for, runtime
    settings = {p: settings_for(p, root) for p in PREDICTORS}
    environment = {p: runtime(settings[p]) for p in PREDICTORS}
    _require(settings == old['settings'] and environment == old['runtime'],
             'Predictor settings/runtime differ from completed G6 experiments')
    references, timing = _references(root, old, parent_summary, bind, baselines, validation_binding)
    arms, jobs = arm_specs(), jobs_in_order()
    estimates = previous.estimate(jobs, arms, timing, hourly_rest=hourly_rest)
    estimates['caveat'] = 'Four completed G6 synthetic-only jobs; G8 stopping and hardware speed can differ. Not an upper bound.'
    return dict(schema_version=1, config=config, banks=[dict(generator=GENERATOR, eeg_path=f'{BANK_ROOT}/bank/eeg.npy')],
        bank_signature=bs, integrity=integrity, baselines=baselines, references=references, data=data,
        source_archive_sha256=old['source_archive_sha256'], selection=old['selection'],
        selection_sha256=_signature(old['selection']), settings=settings, runtime=environment, geometry=old['geometry'],
        validation_binding=validation_binding, arms=arms, jobs=jobs, estimate=estimates, timing_sources=timing,
        consumed_sha256=consumed, code_sha256={p: d for p, d in consumed.items() if p.startswith(('src/', 'scripts/', 'configs/'))},
        cooling=dict(enabled=bool(hourly_rest), work_seconds=3600, rest_seconds=600), **FLAGS)


def disk_requirement(root, contract):
    sizes = dict(pyramidal_cnn=20*1024**2, sf_raw=12*1024**2, tcnet_no_tcn=560*1024**2, population_readout=4*1024**2)
    remaining = sum(sizes[j['predictor']] for j in contract['jobs']
                    if not (Path(root)/OUTPUT/'runs'/j['predictor']/j['arm']/'report.json').exists())
    free = shutil.disk_usage(root).free
    return dict(free_bytes=free, remaining_selected_weight_budget=remaining, reserve_bytes=6*1024**3,
                required_free_bytes=remaining+6*1024**3, sufficient=free >= remaining+6*1024**3)


def readiness(root, *, hourly_rest=False):
    contract = preflight(root, hourly_rest=hourly_rest)
    disk = disk_requirement(root, contract)
    path = Path(root)/OUTPUT/'manifest.json'
    if path.exists():
        saved = _read(path)
        _require(saved['signature'] == _signature(contract) and saved['contract'] == contract,
                 'Existing G8 predictor contract differs; use the identical command')
    return dict(status='ready' if disk['sufficient'] else 'needs_disk_space', new_jobs=4,
        jobs_in_order=contract['jobs'], arms=contract['arms'], integrity=contract['integrity'],
        estimate={k: v for k, v in contract['estimate'].items() if k != 'jobs'}, disk=disk,
        output=str(Path(root)/OUTPUT), validation_samples=3009, validation_role='real_outer_validation',
        historical_results_reused=8, training_steps=0, models_constructed=0, real_eeg_rows_read=0, **FLAGS)


def run(root, *, hourly_rest=False):
    root = Path(root).resolve()
    output = root/OUTPUT
    with _queue_lock(output):
        contract = preflight(root, hourly_rest=hourly_rest)
        signature, total = _signature(contract), len(contract['jobs'])
        path = output/'manifest.json'
        if path.exists():
            _require(_read(path)['contract'] == contract and _read(path)['signature'] == signature,
                     'G8 predictor contract changed; resume with the identical command')
        else:
            _require({p.name for p in output.iterdir()} == {'queue.lock'}, 'Unbound predictor output')
            atomic_json(path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
        if (output/'summary.json').exists():
            summary = _read(output/'summary.json')
            _require(summary['status'] == 'completed' and summary['signature'] == signature
                     and summary['new_training_jobs_completed'] == 4, 'Invalid predictor completion')
            for relative, digest in summary['artifact_sha256'].items():
                _require(_sha(legacy._path(output, relative)) == digest, 'Completed predictor artifact changed')
            print('All four G8 memory predictor jobs are complete; no retraining.', flush=True)
            return summary
        disk = disk_requirement(root, contract)
        _require(disk['sufficient'], f'Need {disk["required_free_bytes"]/1024**3:.2f} GiB free for queue/resume files')
        for relative, digest in contract['code_sha256'].items():
            target = output/'source_snapshot'/relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name+'.copying')
                shutil.copy2(root/relative, temporary)
                _require(_sha(temporary) == digest, 'Source changed while snapshotting')
                os.replace(temporary, target)
            _require(_sha(target) == digest, 'Predictor source snapshot changed')
        for name, value in dict(selection=contract['selection'], estimate=contract['estimate'], integrity=contract['integrity'],
            baselines=contract['baselines'], references=contract['references'],
            queue_plan=dict(signature=signature, jobs=contract['jobs'], arms=contract['arms'])).items():
            atomic_json(output/(name+'.json'), value)
        cooling = CoolingBudget(output/'cooling.json') if hourly_rest else None
        banks = {}
        train = validation = None
        results, active, began = [], None, time.monotonic()
        try:
            data = contract['data']
            train = load_development_split(data['archive_path'], root/data['split_dir'], 'train')
            validation = load_development_split(data['archive_path'], root/data['split_dir'], 'validation')
            conditions = legacy._conditions(root/BANK_ROOT)
            metadata = load_real_metadata(root, train)
            banks[GENERATOR] = np.load(root/contract['banks'][0]['eeg_path'], mmap_mode='r', allow_pickle=False)
            from .c_g8_utility_training import run_job
            for number, job in enumerate(contract['jobs'], 1):
                active = job
                print(f'Job {number}/{total}: {job["predictor"]} / {job["arm"]}', flush=True)
                if cooling:
                    cooling.check()
                atomic_json(output/'progress.json', dict(status='running', active_job=job,
                    completed=len(results), total=total, updated_at_utc=_utc(), **FLAGS))
                view = G8Dataset(train, banks, conditions, job['arm'], contract['selection'], metadata)
                binding = dict(signature=signature, predictor=job['predictor'], arm=job['arm'], seed=11,
                    selection_sha256=contract['selection_sha256'], validation_binding=contract['validation_binding'],
                    train_count=len(view), source_archive_sha256=contract['source_archive_sha256'])
                report = run_job(predictor=job['predictor'], train_data=view, validation_data=validation,
                    destination=output/'runs'/job['predictor']/job['arm'], settings=contract['settings'][job['predictor']],
                    binding=binding, asset_dir=root/'assets/research_routes/vit_base_patch16_224', cooling=cooling)
                results.append(previous.score_job(root, output, contract, job, report))
                write_comparison(output, contract, results)
            if cooling:
                cooling.finish()
            artifacts = {p: _sha(output/p) for p in ('selection.json', 'estimate.json', 'integrity.json',
                         'baselines.json', 'references.json', 'queue_plan.json', 'comparison.csv')}
            for job in contract['jobs']:
                directory = output/'runs'/job['predictor']/job['arm']
                report = _read(directory/'report.json')
                for relative, digest in report['artifact_sha256'].items():
                    artifacts[(directory/relative).relative_to(output).as_posix()] = digest
                for name in ('job.json', 'report.json', 'final_metrics.json'):
                    artifacts[(directory/name).relative_to(output).as_posix()] = _sha(directory/name)
            summary = dict(status='completed', signature=signature, new_training_jobs_completed=4,
                historical_results_reused=8, results=results, completed_at_utc=_utc(),
                validation_samples=3009, validation_role='real_outer_validation',
                current_invocation_seconds=time.monotonic()-began, cooling=cooling.snapshot() if cooling else None,
                artifact_sha256=artifacts, **FLAGS)
            atomic_json(output/'summary.json', summary)
            atomic_json(output/'progress.json', dict(status='completed', completed=4, total=4, **FLAGS))
            print('Completed:', output/'comparison.csv', flush=True)
            return summary
        except BaseException as error:
            atomic_json(output/'progress.json', dict(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                active_job=active, completed=len(results), total=total, error=f'{type(error).__name__}: {error}',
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
