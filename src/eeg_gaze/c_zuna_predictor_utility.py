"""Sixteen fresh ZUNA utility runs using exactly the historical G6/G8 protocol.

Read-only setup accepts a partial bank only to report why training cannot start.
Actual training requires all 13793 committed rows and their completion checksum.
No automatic generation, real-only retraining, calibration or TEST evaluation.
"""
from pathlib import Path
import os
import shutil
import time

import numpy as np

from . import c_predictor_utility as legacy
from . import c_g5_predictor_utility as previous
from . import c_g8_predictor_utility as historical
from . import c_g8_ratio_utility as historical_ratios
from . import c_zuna_utility_training as engine
from .c_zuna_utility_data import PREDICTORS, GENERATOR, COUNT, ZunaDataset, arm_specs, jobs_in_order
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_synthetic_banks import _array_sha
from .c_ratio_data import load_real_metadata, validate_selections
from .development_data import load_development_split
from .research_final_metrics import score_final_prediction
from .c_g6_predictor_utility import write_comparison

CONFIG = 'configs/c_zuna_predictor_utility_v1.json'
OUTPUT = 'artifacts/c_zuna_predictor_utility_v1'
REPORT = 'reports/zuna_predictor_setup_20261127'
BANK_ROOT = 'artifacts/c_zuna_production_v1/zuna_targeted_additional_epoch_002_euler_100/n13793'
BANK_SIGNATURE = '4cc5f7eb5c9a8577d0b6b336046da611fe7d7d55a337d86d10dbdb5d7a507f15'
CHECKPOINT_SHA = '81d677950d41b8235b9abaf91838985bb093bb615f92d33480a9d61c7e23fbd9'
CANDIDATE = 'zuna_targeted_additional_epoch_002_euler_100'
BANK_EEG_SHA = 'b44fb348ee3a39be63b98bc1364be193d67291ad11c4f8ae8b565635f6473037'
CODE = (CONFIG, 'scripts/c_63_train_zuna_predictors.py',
        'src/eeg_gaze/c_zuna_predictor_utility.py', 'src/eeg_gaze/c_zuna_utility_data.py',
        'src/eeg_gaze/c_zuna_utility_training.py', 'src/eeg_gaze/c_g8_ratio_utility.py',
        'src/eeg_gaze/c_g8_ratio_data.py', 'src/eeg_gaze/c_g8_ratio_training.py')
FLAGS = dict(historical.FLAGS)


def inspect_progress(directory, identity, *, count=COUNT):
    """Bounded memory audit of committed rows; never treat preallocated zeros as data."""
    directory = Path(directory)
    meta = _read(directory/'bank.json')
    _require(meta == dict(identity=identity, shape=[count,128,500], dtype='float32',
             axis_order=['sample','channel','time'], units='original_archive_eeg_units', batch_size=4),
             'ZUNA bank identity, shape, units or axes differ')
    expected = {f'{start:08d}.json' for start in range(0,count,4)}
    names = {p.name for p in (directory/'commits').glob('*.json')}
    _require(names <= expected, 'Unexpected ZUNA journal addresses')
    eeg = np.load(directory/'eeg.npy', mmap_mode='r', allow_pickle=False)
    samples, seconds, maximum = 0, 0., 0.
    try:
        _require(eeg.shape == (count,128,500) and eeg.dtype == np.float32 and eeg.flags.c_contiguous,
                 'ZUNA signal array differs')
        for name in sorted(names):
            start = int(Path(name).stem)
            end = min(start+4,count)
            record = _read(directory/'commits'/name)
            part = eeg[start:end]
            _require(record['identity'] == identity and record['start'] == start and record['end'] == end
                     and record['eeg_sha256'] == _array_sha(part), 'Committed ZUNA chunk changed')
            _require(np.isfinite(part).all() and np.all(np.std(part.astype(np.float64),axis=(1,2)) > 0),
                     'Invalid finite/nonconstant ZUNA windows')
            _require(np.isfinite(record['generation_seconds']) and record['generation_seconds'] >= 0,
                     'Invalid generation timing')
            samples += end-start
            seconds += record['generation_seconds']
            maximum = max(maximum, float(np.abs(part).max()))
    finally:
        eeg._mmap.close()
    completed = (directory/'result.json').exists()
    digest = None
    if completed:
        result = _read(directory/'result.json')
        _require(names == expected and result['status'] == 'completed' and result['identity'] == identity
                 and result['samples'] == count and result['shape'] == meta['shape']
                 and result['dtype'] == meta['dtype'] and result['units'] == meta['units']
                 and result['eeg_file'] == 'eeg.npy', 'ZUNA completion is inconsistent')
        digest = _sha(directory/'eeg.npy')
        _require(digest == result['eeg_sha256'] and np.isclose(seconds,result['generation_seconds'],rtol=1e-10),
                 'Completed ZUNA bank checksum/timing differs')
    return dict(status='complete_verified' if completed else 'incomplete_verified',
        complete=completed, samples=samples, required_samples=count, missing_samples=count-samples,
        commits_verified=len(names), generation_seconds=seconds, eeg_sha256=digest,
        channels=128, time_samples=500, finite=True, nonconstant_windows=True,
        max_absolute_original_units=maximum, scientific_quality_claim=False)


def verify_bank_metadata(root, base, config, bind):
    for name in ('manifest.json','conditions.json','conditions.npz','condition_source_rows.npz','dataset.json','bank/bank.json'):
        bind(f'{BANK_ROOT}/{name}')
    manifest = _read(root/BANK_ROOT/'manifest.json')
    bc = manifest['contract']
    _require(_signature(bc) == manifest['signature'] == config['bank_signature'] == BANK_SIGNATURE,
             'Expected the frozen n13793 ZUNA production contract')
    _require(bc['count'] == COUNT and bc['candidate'] == CANDIDATE
             and bc['checkpoint_sha256'] == config['bank_checkpoint_sha256'] == CHECKPOINT_SHA,
             'Wrong ZUNA checkpoint/count')
    for relative,digest in bc['code_sha256'].items():
        bind(f'{BANK_ROOT}/source_snapshot/{relative}',digest)
    normalization = 'artifacts/c_generator_normalization_v1/normalization.json'
    _require(bc['consumed_sha256'][normalization] == base['consumed_sha256'][normalization],
             'ZUNA normalization differs from historical protocol')
    original = legacy._conditions(root/historical.BANK_ROOT)
    conditions = legacy._conditions(root/BANK_ROOT)
    _require(set(original) == set(conditions) and all(np.array_equal(v,conditions[k]) for k,v in original.items()),
             'ZUNA must use the exact historical 13793 conditions, not repeated 9656 signals')
    with np.load(root/BANK_ROOT/'condition_source_rows.npz',allow_pickle=False) as source:
        _require(source.files == ['source_row'] and np.array_equal(source['source_row'],np.arange(COUNT))
                 and _array_sha(source['source_row']) == bc['source_row_sha256'], 'ZUNA source row order differs')
    condition_sha = bind(f'{BANK_ROOT}/conditions.npz')
    labels = _read(root/BANK_ROOT/'conditions.json')
    _require(labels['identity'] == dict(signature=BANK_SIGNATURE,role='production_conditions')
             and labels['sha256'] == condition_sha, 'ZUNA condition binding differs')
    dataset = _read(root/BANK_ROOT/'dataset.json')
    _require(dataset['signature'] == BANK_SIGNATURE and dataset['conditions_sha256'] == condition_sha
             and dataset['samples_per_model'] == COUNT and dataset['sampling_hz'] == 500
             and dataset['time_samples'] == 500 and dataset['native_sampling_hz'] == 256
             and dataset['channel_names'] == [f'E{i}' for i in range(1,129)] and dataset['omitted_channel'] == 'Cz'
             and dataset['eeg_units'] == 'original_archive_eeg_units' and dataset['gaze_units'] == 'pixels',
             'ZUNA dataset export metadata differs')
    identity = dict(signature=BANK_SIGNATURE,candidate=CANDIDATE,checkpoint_sha256=CHECKPOINT_SHA,
                    conditions_sha256=condition_sha,source_row_sha256=bc['source_row_sha256'])
    return conditions,identity


def zuna_references(root, base, bind):
    """Reused G6 controls plus sixteen completed G8 results; no weight loading."""
    extra,timing = historical_ratios._extra_references(root,base,bind)
    references = [*base['references'],*extra]
    timing = [*base['timing_sources'],*timing]
    for folder in (historical.OUTPUT,historical_ratios.OUTPUT):
        summary = _read(root/folder/'summary.json')
        manifest = _read(root/folder/'manifest.json')
        _require(summary['status'] == 'completed' and summary['signature'] == manifest['signature']
                 == _signature(manifest['contract']), 'Historical G8 completion differs')
        for row in summary['results']:
            path = row['report_path']
            bind(path,row['training_report_sha256'])
            report = _read(root/path)
            _require(report['status'] == 'completed' and report['training_finished']
                     and report['binding']['caller']['validation_binding'] == base['validation_binding']
                     and report['binding']['caller']['predictor'] == row['predictor']
                     and report['binding']['caller']['arm'] == row['arm']
                     and report['binding']['train_count'] == COUNT, 'G8 reference identity differs')
            prediction = (Path(path).parent/'validation_predictions.npz').as_posix()
            bind(prediction,row['prediction_sha256'])
            _require(row['prediction_sha256'] == report['artifact_sha256']['validation_predictions.npz'],
                     'G8 reference prediction checksum differs')
            with np.load(root/prediction,allow_pickle=False) as values, np.load(
                    root/base['baselines'][row['predictor']]['prediction_path'],allow_pickle=False) as baseline:
                _require(all(np.array_equal(values[k],baseline[k]) for k in ('targets_xy','subject_ids','source_indices')),
                         'Historical G8 validation order differs')
                metrics = score_final_prediction(values['predicted_xy'],values['targets_xy'],values['subject_ids'].tolist(),
                    pixels_per_mm=2.,geometry=base['geometry'])
            legacy._same_metrics(metrics,row['metrics'])
            legacy._same_metrics(metrics,report['metrics'])
            family = previous._family(row['arm'])
            references.append(dict(row,status='reused',family=family,training_steps_this_run=0))
            timing.append(dict(predictor=row['predictor'],arm=row['arm'],family=family,
                epoch_seconds=report['epoch_active_seconds'],epochs=report['epoch'],report_path=path))
    _require(len(references) == 44 and len({(r['predictor'],r['arm']) for r in references}) == 44,
             'Expected 44 unique historical results plus four full-real baselines')
    return references,timing


def preflight(root, *, require_complete=True):
    root = Path(root).resolve()
    config = _read(root/CONFIG)
    fixed = dict(schema_version=1,seed=11,predictors=list(PREDICTORS),arms_in_order=[a['id'] for a in arm_specs()],
        new_jobs=16,samples_per_arm=COUNT,validation_samples=3009,bank_root=BANK_ROOT,
        output_root=OUTPUT,report_root=REPORT,work_seconds=3600,rest_seconds=600,test_evaluation=False,calibration=False)
    _require(all(type(config.get(k)) is type(v) and config[k] == v for k,v in fixed.items()),
             'Expected the exact historical sixteen-job protocol')
    print('Checking completed G8/G6 references, frozen settings and original real split...',flush=True)
    base = historical.preflight(root,hourly_rest=True)
    consumed = dict(base['consumed_sha256'])
    def bind(relative,expected=None):
        path = legacy._path(root,relative)
        if relative not in consumed:
            before = path.stat()
            consumed[relative] = _sha(path)
            after = path.stat()
            _require((before.st_size,before.st_mtime_ns) == (after.st_size,after.st_mtime_ns),'Input changed while hashing')
        _require(expected is None or consumed[relative] == expected,f'Frozen input changed: {relative}')
        return consumed[relative]
    for source in config['reference_sources']:
        for name in ('manifest','summary'):
            bind(f'{source["root"]}/{name}.json',source[name+'_sha256'])
    for relative in CODE:
        bind(relative)
    for name,digest in config['completed_bank_metadata_sha256'].items():
        _require(name in ('summary.json','bank/result.json'),'Unexpected completed-bank metadata path')
        bind(f'{BANK_ROOT}/{name}',digest)
    _require(set(config['completed_bank_metadata_sha256']) == {'summary.json','bank/result.json'},
             'Both bank completion records must be pinned')
    conditions,identity = verify_bank_metadata(root,base,config,bind)
    print('Checking ZUNA committed signal rows; preallocated unfinished rows are excluded...',flush=True)
    integrity = inspect_progress(root/BANK_ROOT/'bank',identity)
    if require_complete:
        _require(integrity['complete'],f'ZUNA bank incomplete: {integrity["samples"]}/{COUNT}. '
                 'Resume c_62_build_zuna_bank.py run --count 13793 first; no predictor started.')
    if integrity['complete']:
        bind(f'{BANK_ROOT}/bank/result.json')
        _require(integrity['eeg_sha256'] == config['bank_eeg_sha256'] == BANK_EEG_SHA,
                 'Expected the reviewed completed 13793-row signal bank')
        summary = _read(root/BANK_ROOT/'summary.json')
        _require(summary['status'] == 'completed' and summary['signature'] == BANK_SIGNATURE
                 and summary['count'] == COUNT and summary['candidate'] == CANDIDATE
                 and summary['bank'] == _read(root/BANK_ROOT/'bank/result.json'),
                 'Producer completion reports disagree')
        consumed[f'{BANK_ROOT}/bank/eeg.npy'] = integrity['eeg_sha256']
    references,timing = zuna_references(root,base,bind)
    settings = {p:engine.settings_for(p,root) for p in PREDICTORS}
    environment = {p:engine.runtime(settings[p]) for p in PREDICTORS}
    _require(settings == base['settings'] and environment == base['runtime'], 'Historical settings/runtime changed')
    storage = {}
    _require(set(config['storage_evidence']) == set(PREDICTORS),'Storage reference predictors differ')
    for predictor,evidence in config['storage_evidence'].items():
        bind(evidence['report_path'],evidence['report_sha256'])
        report = _read(root/evidence['report_path'])
        _require(report['predictor'] == predictor and report['binding']['settings'] == settings[predictor]
                 and report['artifact_sha256']['selected.pt'] == evidence['selected_sha256']
                 and type(evidence['selected_bytes']) is int and evidence['selected_bytes'] >= report['parameter_count']*4,
                 'Selected-weight storage evidence differs from the historical architecture')
        storage[predictor] = evidence['selected_bytes']+4*1024**2
    jobs,arms = jobs_in_order(),arm_specs()
    estimate = previous.estimate(jobs,arms,timing,hourly_rest=True)
    estimate['caveat'] = 'Historical G6 and G8 same-predictor/same-fraction epoch sums; ZUNA stopping may differ. Not an upper bound. Predictor queue only; no generator inference.'
    return dict(schema_version=1,config=config,banks=[dict(generator=GENERATOR,eeg_path=f'{BANK_ROOT}/bank/eeg.npy')],
        bank_signature=BANK_SIGNATURE,integrity=integrity,baselines=base['baselines'],references=references,
        data=base['data'],source_archive_sha256=base['source_archive_sha256'],selection=base['selection'],
        selection_sha256=base['selection_sha256'],settings=settings,runtime=environment,geometry=base['geometry'],
        validation_binding=base['validation_binding'],arms=arms,jobs=jobs,estimate=estimate,timing_sources=timing,
        selected_weight_budget_bytes=storage,
        consumed_sha256=consumed,code_sha256={p:d for p,d in consumed.items() if p.startswith(('src/','scripts/','configs/'))},
        cooling=dict(enabled=True,work_seconds=3600,rest_seconds=600),**FLAGS)


def disk_requirement(root,contract):
    sizes = contract['selected_weight_budget_bytes']
    remaining = sum(sizes[j['predictor']] for j in contract['jobs']
                    if not (Path(root)/OUTPUT/'runs'/j['predictor']/j['arm']/'report.json').exists())
    free,reserve = shutil.disk_usage(root).free,6*1024**3
    return dict(free_bytes=free,remaining_selected_weight_budget=remaining,reserve_bytes=reserve,
                required_free_bytes=remaining+reserve,sufficient=free >= remaining+reserve)


def readiness(root):
    root = Path(root).resolve()
    contract = preflight(root,require_complete=False)
    disk = disk_requirement(root,contract)
    path = root/OUTPUT/'manifest.json'
    if path.exists():
        saved = _read(path)
        _require(saved['signature'] == _signature(contract) and saved['contract'] == contract,'Existing ZUNA queue changed')
    issues = []
    if not contract['integrity']['complete']:
        issues.append('Finish the 13793-row ZUNA bank; 9656 is a separate dataset and is not used as a substitute.')
    if not disk['sufficient']:
        issues.append('Insufficient disk space for selected weights and active resumable checkpoints.')
    result = dict(status='ready' if not issues else 'waiting_for_prerequisites',issues=issues,new_jobs=16,
        jobs_in_order=contract['jobs'],arms=contract['arms'],integrity=contract['integrity'],
        estimate={k:v for k,v in contract['estimate'].items() if k != 'jobs'},disk=disk,
        output=str(root/OUTPUT),validation_samples=3009,validation_role='real_outer_validation',
        historical_results_reused=48,training_steps=0,models_constructed=0,real_eeg_rows_read=0,**FLAGS)
    atomic_json(root/REPORT/'readiness.json',result)
    return result


def verify_completed(output,summary,signature):
    _require(summary['status'] == 'completed' and summary['signature'] == signature
             and summary['new_training_jobs_completed'] == 16
             and [{k:r[k] for k in ('predictor','arm')} for r in summary['results']] == jobs_in_order(),
             'Invalid ZUNA predictor completion')
    for relative,digest in summary['artifact_sha256'].items():
        _require(_sha(legacy._path(output,relative)) == digest,'Completed predictor artifact changed')


def run(root):
    root = Path(root).resolve()
    output = root/OUTPUT
    # Producer bank lock prevents training against a concurrently resumed writer.
    with _queue_lock(root/BANK_ROOT):
        contract = preflight(root,require_complete=True)
        with _queue_lock(output):
            return _run_locked(root,output,contract)


def _run_locked(root,output,contract):
    _require(contract['integrity']['complete'] and contract['integrity']['samples'] == COUNT,
             'All 13793 bank rows must be complete before training')
    signature = _signature(contract)
    manifest = dict(signature=signature,contract=contract)
    path = output/'manifest.json'
    if path.exists():
        _require(_read(path) == manifest,'Existing ZUNA predictor contract changed')
    if (output/'summary.json').exists():
        summary = _read(output/'summary.json')
        _require(path.exists(),'Completed queue has no manifest')
        verify_completed(output,summary,signature)
        print('All sixteen ZUNA jobs are complete and verified; no retraining.',flush=True)
        return summary
    disk = disk_requirement(root,contract)
    _require(disk['sufficient'],f'Need {disk["required_free_bytes"]/1024**3:.2f} GiB free for this queue')
    if not path.exists():
        _require({p.name for p in output.iterdir()} <= {'queue.lock'},'Unbound predictor output')
        atomic_json(path,manifest)
    for relative,digest in contract['code_sha256'].items():
        target = output/'source_snapshot'/relative
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary = target.with_name(target.name+'.copying')
            shutil.copy2(root/relative,temporary)
            _require(_sha(temporary) == digest,'Source changed while snapshotting')
            os.replace(temporary,target)
        _require(_sha(target) == digest,'Predictor source snapshot changed')
    for name in ('selection','estimate','integrity','baselines','references'):
        atomic_json(output/(name+'.json'),contract[name])
    atomic_json(output/'queue_plan.json',dict(signature=signature,jobs=contract['jobs'],arms=contract['arms']))
    cooling = CoolingBudget(output/'cooling.json',3600,600)
    train = validation = bank = None
    results,active,began = [],None,time.monotonic()
    try:
        data = contract['data']
        train = load_development_split(data['archive_path'],root/data['split_dir'],'train')
        validation = load_development_split(data['archive_path'],root/data['split_dir'],'validation')
        conditions = legacy._conditions(root/BANK_ROOT)
        metadata = load_real_metadata(root,train)
        validate_selections(metadata,conditions,contract['selection'])
        bank = np.load(root/contract['banks'][0]['eeg_path'],mmap_mode='r',allow_pickle=False)
        for number,job in enumerate(contract['jobs'],1):
            active = job
            cooling.check()
            print(f'ZUNA job {number}/16: {job["predictor"]} / {job["arm"]}; real outer-validation n=3009.',flush=True)
            atomic_json(output/'progress.json',dict(status='running',active_job=job,completed=len(results),total=16,
                updated_at_utc=_utc(),**FLAGS))
            view = ZunaDataset(train,{GENERATOR:bank},conditions,job['arm'],contract['selection'],metadata)
            binding = dict(signature=signature,predictor=job['predictor'],arm=job['arm'],seed=11,
                selection_sha256=contract['selection_sha256'],validation_binding=contract['validation_binding'],
                train_count=len(view),source_archive_sha256=contract['source_archive_sha256'])
            report = engine.run_job(predictor=job['predictor'],train_data=view,validation_data=validation,
                destination=output/'runs'/job['predictor']/job['arm'],settings=contract['settings'][job['predictor']],
                binding=binding,asset_dir=root/'assets/research_routes/vit_base_patch16_224',cooling=cooling)
            results.append(previous.score_job(root,output,contract,job,report))
            write_comparison(output,contract,results)
        cooling.finish()
        # Stable inputs are checked again before claiming completion.
        for relative,digest in contract['consumed_sha256'].items():
            _require(_sha(legacy._path(root,relative)) == digest,f'Input changed during training: {relative}')
        files = ['selection.json','estimate.json','integrity.json','baselines.json','references.json','queue_plan.json','comparison.csv']
        artifacts = {p:_sha(output/p) for p in files}
        for job in contract['jobs']:
            directory = output/'runs'/job['predictor']/job['arm']
            report = _read(directory/'report.json')
            for name,digest in report['artifact_sha256'].items():
                artifacts[(directory/name).relative_to(output).as_posix()] = digest
            for name in ('job.json','report.json','final_metrics.json'):
                artifacts[(directory/name).relative_to(output).as_posix()] = _sha(directory/name)
        summary = dict(status='completed',signature=signature,new_training_jobs_completed=16,historical_results_reused=48,
            comparison_rows=64,results=results,validation_samples=3009,validation_role='real_outer_validation',
            completed_at_utc=_utc(),current_invocation_seconds=time.monotonic()-began,cooling=cooling.snapshot(),
            artifact_sha256=artifacts,**FLAGS)
        atomic_json(output/'summary.json',summary)
        atomic_json(output/'progress.json',dict(status='completed',completed=16,total=16,**FLAGS))
        print('Completed ZUNA comparison:',output/'comparison.csv',flush=True)
        return summary
    except BaseException as error:
        atomic_json(output/'progress.json',dict(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
            active_job=active,completed=len(results),total=16,error=f'{type(error).__name__}: {error}',updated_at_utc=_utc(),**FLAGS))
        raise
    finally:
        cooling.finish()
        if train is not None:
            train.close()
        if validation is not None:
            validation.close()
        if bank is not None:
            bank._mmap.close()
