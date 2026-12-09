"""Sixteen G6 predictor runs, synthetic first; immutable historical protocol.

No generation or pilot training. Preflight scans the completed G6 bank, checks
the original TRAIN/VALIDATION split and exact nested ratio selections, and
reuses historical scores/timings without requiring old synthetic bank arrays.
"""
import csv
import io
from pathlib import Path
import shutil
import time
import numpy as np

from . import c_predictor_utility as legacy
from . import c_population_utility as population
from . import c_g5_predictor_utility as previous
from .c_g6_utility_data import PREDICTORS, GENERATOR, COUNT, G6Dataset, arm_specs, jobs_in_order
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_synthetic_g6_bank import OUTPUT as BANK_ROOT, CHECKPOINT, CANDIDATE, verify_selected_checkpoint, VALIDATED
from .c_synthetic_banks import _array_sha
from .c_generator_g6_sampling import _load_conditions
from .c_ratio_data import load_real_metadata, validate_selections
from .development_data import load_development_split
from .research_final_metrics import score_final_prediction

CONFIG = 'configs/c_g6_predictor_utility_v1.json'
OUTPUT = 'artifacts/c_g6_predictor_utility_v1'
CODE = (CONFIG, 'scripts/c_27_train_g6_predictors.py', 'scripts/c_14_train_ratios_compatible.py',
        'src/eeg_gaze/c_g6_predictor_utility.py', 'src/eeg_gaze/c_g6_utility_data.py',
        'src/eeg_gaze/c_g6_utility_training.py', 'src/eeg_gaze/c_g5_predictor_utility.py',
        'src/eeg_gaze/c_synthetic_g6_bank.py', 'src/eeg_gaze/c_generator_g6_sampling.py',
        'src/eeg_gaze/c_synthetic_banks.py', 'src/eeg_gaze/c_synthetic_g5_banks.py')
FLAGS = dict(test_arrays_accessed=False, test_evaluated=False, calibration_performed=False,
             generated_samples=0, full_real_reference_retrained=False, matched_real_controls_retrained=False)


def inspect_bank(directory, expected_identity, *, scan=True):
    """Verify completion/hash and every committed chunk; no model or EEG transform."""
    directory = Path(directory)
    result, meta = _read(directory/'result.json'), _read(directory/'bank.json')
    _require(result['status'] == 'completed' and result['identity'] == meta['identity'] == expected_identity,
             'G6 bank is incomplete or has a different identity')
    _require(result['shape'] == meta['shape'] == [COUNT,128,500]
             and result['dtype'] == meta['dtype'] == 'float32'
             and result['units'] == meta['units'] == 'original_archive_eeg_units'
             and meta['axis_order'] == ['sample','channel','time'] and meta['batch_size'] == 4,
             'G6 bank shape, units or channel axes changed')
    _require(_sha(directory/'eeg.npy') == result['eeg_sha256'], 'Completed G6 signal checksum differs')
    array = np.load(directory/'eeg.npy', mmap_mode='r', allow_pickle=False)
    try:
        _require(array.shape == (COUNT,128,500) and array.dtype == np.float32, 'Invalid actual bank shape/dtype')
        if not scan:
            return dict(status='verified', samples=COUNT, eeg_sha256=result['eeg_sha256'])
        expected_names = {f'{start:08d}.json' for start in range(0,COUNT,4)}
        _require({p.name for p in (directory/'commits').glob('*.json')} == expected_names, 'Incomplete bank journal')
        max_abs = 0.
        for start in range(0,COUNT,4):
            end = min(start+4,COUNT)
            commit = _read(directory/'commits'/f'{start:08d}.json')
            part = array[start:end]
            _require(commit['identity'] == expected_identity and commit['start'] == start and commit['end'] == end
                     and commit['eeg_sha256'] == _array_sha(part), 'Bank chunk/row order changed')
            _require(np.isfinite(part).all(), f'Nonfinite EEG in bank rows {start}:{end}')
            _require(np.all(np.std(part.astype(np.float64), axis=(1,2)) > 0), 'Constant synthetic EEG window')
            max_abs = max(max_abs,float(np.abs(part).max()))
        return dict(status='passed', samples=COUNT, channels=128, time_samples=500,
                    commits_verified=len(expected_names), eeg_sha256=result['eeg_sha256'],
                    finite=True, nonconstant_windows=True, max_absolute_original_units=max_abs,
                    scientific_quality_claim=False)
    finally:
        array._mmap.close()


def preflight(root, *, hourly_rest=False):
    root = Path(root).resolve()
    config = _read(root/CONFIG)
    _require(config['schema_version'] == 1 and config['predictors'] == list(PREDICTORS)
             and config['arms_in_order'] == [a['id'] for a in arm_specs()]
             and config['new_jobs'] == 16 and config['seed'] == 11 and config['bank_root'] == BANK_ROOT
             and config['samples_per_arm'] == COUNT and config['validation_samples'] == 3009
             and config['work_seconds'] == 3600 and config['rest_seconds'] == 600
             and config['output_root'] == OUTPUT and config['test_evaluation'] is False and config['calibration'] is False,
             'Expected sixteen G6 jobs with the four pure-synthetic jobs first')
    consumed = {}
    def bind(relative, expected=None):
        path = legacy._path(root, relative)
        if relative not in consumed:
            before = path.stat()
            consumed[relative] = _sha(path)
            after = path.stat()
            _require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns), 'Input changed while hashing')
        _require(expected is None or consumed[relative] == expected, f'Frozen input changed: {relative}')
        return consumed[relative]
    manifests, summaries = {}, {}
    for source in config['reference_sources']:
        directory = source['root']
        for name in ('manifest','summary'):
            bind(f'{directory}/{name}.json', source[name+'_sha256'])
        m, s = [_read(root/directory/(name+'.json')) for name in ('manifest','summary')]
        _require(s['status']=='completed' and s['signature']==m['signature']==_signature(m['contract']),
                 'Historical experiment incomplete or changed')
        manifests[directory], summaries[directory] = m, s
    old = manifests['artifacts/c_ratio_utility_v1']['contract']
    # Bind reused numerical code, protocol settings, split metadata and image initializer.
    for p, digest in old['consumed_sha256'].items():
        if p.startswith(('src/','scripts/','configs/','assets/','provenance/','requirements',
                         'artifacts/a0_20261022/','artifacts/c_generator_split_v1/',
                         'artifacts/c_generator_normalization_v1/')):
            bind(p,digest)
    for p in CODE:
        bind(p)
    bank_manifest = _read(root/BANK_ROOT/'manifest.json')
    bank_summary = _read(root/BANK_ROOT/'summary.json')
    bc, bs = bank_manifest['contract'], bank_manifest['signature']
    _require(_signature(bc)==bs==bank_summary['signature'] and bank_summary['status']=='completed'
             and bank_summary['candidate']==CANDIDATE and bank_summary['epoch']==30
             and bank_summary['mode']=='production', 'Selected G6 bank is incomplete')
    validated = _read(root/VALIDATED/'manifest.json')
    _require(_signature(validated['contract'])==validated['signature'], 'Validation manifest changed')
    verify_selected_checkpoint(bc,validated['contract'])
    _require(bc['training_contract']['source_archive_sha256']==old['source_archive_sha256'], 'Source archive differs')
    _require(bc['normalization_sha256']==consumed['artifacts/c_generator_normalization_v1/normalization.json'],
             'Production normalization differs from the historical experiments')
    for name in ('manifest.json','summary.json','conditions.json','conditions.npz','bank/result.json','bank/bank.json'):
        bind(f'{BANK_ROOT}/{name}')
    bind(f'{VALIDATED}/manifest.json')
    labels_meta = _read(root/BANK_ROOT/'conditions.json')
    _require(labels_meta['signature']==bs and labels_meta['sha256']==consumed[f'{BANK_ROOT}/conditions.npz'],
             'Production conditions changed')
    print('Checking completed G6 bank, all13793 windows and journal...',flush=True)
    integrity = inspect_bank(root/BANK_ROOT/'bank',dict(signature=bs,candidate=CANDIDATE))
    consumed[f'{BANK_ROOT}/bank/eeg.npy'] = integrity['eeg_sha256']
    _require(bank_summary['bank']==_read(root/BANK_ROOT/'bank/result.json'), 'Bank completion summaries disagree')
    source_conditions, _, no_real = _load_conditions(root,bc)
    conditions = legacy._conditions(root/BANK_ROOT)
    _require(no_real is None and set(conditions)==set(source_conditions)
             and all(np.array_equal(conditions[k],source_conditions[k]) for k in conditions),
             'G6 bank conditions do not match the original TRAIN-only conditions')
    for p,digest in bc['consumed_sha256'].items():
        if p.endswith(('conditions.npz','conditions.json')):
            bind(p,digest)
    data=old['data']
    train=validation=None
    try:
        print('Checking frozen real TRAIN/VALIDATION and historical subset selections...',flush=True)
        train=load_development_split(data['archive_path'],root/data['split_dir'],'train')
        validation=load_development_split(data['archive_path'],root/data['split_dir'],'validation')
        _require(len(train)==COUNT and len(validation)==3009 and not set(train.subject_ids)&set(validation.subject_ids),
                 'Outer split changed')
        baselines,current_data=legacy._baseline_members(root,_read(root/legacy.CONFIG),bind,train,validation)
        more,pop_data=population._baseline_members(root,_read(root/population.CONFIG),bind,train,validation)
        baselines.update(more)
        _require(current_data==pop_data==data and baselines==old['baselines'], 'Historical real-only references changed')
        validation_binding=_signature(dict(indices=validation.indices.tolist(),subjects=list(validation.subject_ids)))
        _require(validation_binding==old['validation_binding'],'Real validation alignment changed')
        metadata=load_real_metadata(root,train)
        validate_selections(metadata,conditions,old['selection'])
    finally:
        if train is not None: train.close()
        if validation is not None: validation.close()
    from .c_g6_utility_training import settings_for,runtime
    settings={p:settings_for(p,root) for p in PREDICTORS}
    environment={p:runtime(settings[p]) for p in PREDICTORS}
    _require(settings==old['settings'] and environment==old['runtime'],'Predictor settings/runtime differ from historical runs')
    # Reuse all previous ratios/controls and pure-synthetic results, including G5.
    historical=[]
    for summary in summaries.values():
        historical.extend(summary['results'])
    extra=manifests['artifacts/c_g5_synthetic_utility_v1']['contract']
    historical.extend(r for r in extra['references'] if r['arm'].startswith('synthetic_'))
    references,timing,seen=[],[],set()
    for row in historical:
        key=(row['predictor'],row['arm'])
        _require(key not in seen,'Duplicate historical result')
        seen.add(key)
        path=row['report_path']
        # Old pure-synthetic reference rows keep their report digest in the
        # frozen parent input registry, rather than duplicating it in the row.
        report_digest=row.get('training_report_sha256',extra['consumed_sha256'].get(path))
        _require(isinstance(report_digest,str),'Historical report lacks a bound checksum')
        bind(path,report_digest)
        report=_read(root/path)
        _require(report['status']=='completed' and report['binding']['caller']['validation_binding']==validation_binding
                 and report['binding']['caller']['predictor']==row['predictor']
                 and report['binding']['caller']['arm']==row['arm'],'Historical result identity differs')
        predpath=(Path(path).parent/'validation_predictions.npz').as_posix()
        bind(predpath,row['prediction_sha256'])
        _require(row['prediction_sha256']==report['artifact_sha256']['validation_predictions.npz'],'Prediction digest differs')
        with np.load(root/predpath,allow_pickle=False) as z, np.load(root/baselines[row['predictor']]['prediction_path'],allow_pickle=False) as base:
            _require(all(np.array_equal(z[k],base[k]) for k in ('targets_xy','subject_ids','source_indices')),
                     'Historical prediction rows/labels differ')
            metrics=score_final_prediction(z['predicted_xy'],z['targets_xy'],z['subject_ids'].tolist(),pixels_per_mm=2.,geometry=old['geometry'])
        legacy._same_metrics(metrics,row['metrics']); legacy._same_metrics(metrics,report['metrics'])
        family=previous._family(row['arm'])
        references.append(dict(row,status='reused',family=family,training_steps_this_run=0))
        timing.append(dict(predictor=row['predictor'],family=family,epoch_seconds=report['epoch_active_seconds'],
                           report_path=path,epochs=report['epoch']))
    arms,jobs=arm_specs(),jobs_in_order()
    estimates=previous.estimate(jobs,arms,timing,hourly_rest=hourly_rest)
    estimates['caveat']='Historical G1-G5 training times by predictor/family; no new training. G6 stopping may differ; not an upper bound.'
    return dict(schema_version=1,config=config,banks=[dict(generator=GENERATOR,eeg_path=f'{BANK_ROOT}/bank/eeg.npy')],
        bank_signature=bs,integrity=integrity,baselines=baselines,references=references,data=data,
        source_archive_sha256=old['source_archive_sha256'],selection=old['selection'],selection_sha256=_signature(old['selection']),
        settings=settings,runtime=environment,geometry=old['geometry'],validation_binding=validation_binding,
        arms=arms,jobs=jobs,estimate=estimates,timing_sources=timing,consumed_sha256=consumed,
        code_sha256={p:d for p,d in consumed.items() if p.startswith(('src/','scripts/','configs/'))},
        cooling=dict(enabled=bool(hourly_rest),work_seconds=3600,rest_seconds=600),**FLAGS)


def disk_requirement(root,contract):
    sizes=dict(pyramidal_cnn=20*1024**2,sf_raw=12*1024**2,tcnet_no_tcn=560*1024**2,population_readout=4*1024**2)
    remaining=sum(sizes[j['predictor']] for j in contract['jobs']
                  if not (Path(root)/OUTPUT/'runs'/j['predictor']/j['arm']/'report.json').exists())
    free=shutil.disk_usage(root).free
    return dict(free_bytes=free,remaining_selected_weight_budget=remaining,reserve_bytes=6*1024**3,
                required_free_bytes=remaining+6*1024**3,sufficient=free>=remaining+6*1024**3)


def write_comparison(output,contract,results):
    fields=['predictor','arm','status','real_count','synthetic_count','train_count','selected_epoch',
            'coordinate_rmse_mm','mean_euclidean_mm','hit_rate_50mm_percent','r2_percent','delta_vs_full_real_rmse_mm']
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
    for p in PREDICTORS:
        baseline=contract['baselines'][p]
        for row in [baseline,*[r for r in contract['references'] if r['predictor']==p],*[r for r in results if r['predictor']==p]]:
            value={k:row.get(k) for k in fields}
            value.update({k:row['metrics'][k] for k in ('coordinate_rmse_mm','mean_euclidean_mm','hit_rate_50mm_percent','r2_percent')})
            value['delta_vs_full_real_rmse_mm']=row['metrics']['coordinate_rmse_mm']-baseline['metrics']['coordinate_rmse_mm']
            writer.writerow(value)
    legacy._atomic_text(output/'comparison.csv',stream.getvalue())


def run(root,*,hourly_rest=False):
    root=Path(root).resolve();output=root/OUTPUT
    with _queue_lock(output):
        contract=preflight(root,hourly_rest=hourly_rest)
        signature=_signature(contract);total=len(contract['jobs'])
        path=output/'manifest.json'
        if path.exists():
            _require(_read(path)['contract']==contract and _read(path)['signature']==signature,'Existing G6 queue binding changed')
        else:
            _require(not any(p.name!='queue.lock' for p in output.iterdir()),'Unbound output exists')
            atomic_json(path,dict(signature=signature,contract=contract,created_at_utc=_utc()))
        if (output/'summary.json').exists():
            s=_read(output/'summary.json')
            _require(s['status']=='completed' and s['signature']==signature and s['new_training_jobs_completed']==total,'Invalid completion')
            for p,d in s['artifact_sha256'].items():
                _require(_sha(legacy._path(output,p))==d,'Completed artifact changed')
            print('All16 G6 predictor jobs already complete; no retraining.',flush=True)
            return s
        disk=disk_requirement(root,contract)
        _require(disk['sufficient'],f'Need {disk["required_free_bytes"]/1024**3:.2f} GiB free for queue/resume files')
        for p,d in contract['code_sha256'].items():
            target=output/'source_snapshot'/p;target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copy2(root/p,target)
            _require(_sha(target)==d,'Source snapshot changed')
        for name,value in dict(selection=contract['selection'],estimate=contract['estimate'],integrity=contract['integrity'],
            baselines=contract['baselines'],references=contract['references'],
            queue_plan=dict(signature=signature,jobs=contract['jobs'],arms=contract['arms'])).items():
            atomic_json(output/(name+'.json'),value)
        cooling=CoolingBudget(output/'cooling.json') if hourly_rest else None
        banks={};train=validation=None;results=[];active=None;began=time.monotonic()
        try:
            data=contract['data']
            train=load_development_split(data['archive_path'],root/data['split_dir'],'train')
            validation=load_development_split(data['archive_path'],root/data['split_dir'],'validation')
            conditions=legacy._conditions(root/BANK_ROOT);metadata=load_real_metadata(root,train)
            banks[GENERATOR]=np.load(root/contract['banks'][0]['eeg_path'],mmap_mode='r',allow_pickle=False)
            from .c_g6_utility_training import run_job
            for number,job in enumerate(contract['jobs'],1):
                active=job
                print(f'Job {number}/{total}: {job["predictor"]} / {job["arm"]}',flush=True)
                if cooling:cooling.check()
                atomic_json(output/'progress.json',dict(status='running',active_job=job,completed=len(results),total=total,updated_at_utc=_utc(),**FLAGS))
                view=G6Dataset(train,banks,conditions,job['arm'],contract['selection'],metadata)
                binding=dict(signature=signature,predictor=job['predictor'],arm=job['arm'],seed=11,
                    selection_sha256=contract['selection_sha256'],validation_binding=contract['validation_binding'],
                    train_count=len(view),source_archive_sha256=contract['source_archive_sha256'])
                report=run_job(predictor=job['predictor'],train_data=view,validation_data=validation,
                    destination=output/'runs'/job['predictor']/job['arm'],settings=contract['settings'][job['predictor']],
                    binding=binding,asset_dir=root/'assets/research_routes/vit_base_patch16_224',cooling=cooling)
                results.append(previous.score_job(root,output,contract,job,report))
                write_comparison(output,contract,results)
            if cooling:cooling.finish()
            artifacts={p:_sha(output/p) for p in ('selection.json','estimate.json','integrity.json','baselines.json',
                                                  'references.json','queue_plan.json','comparison.csv')}
            for job in contract['jobs']:
                directory=output/'runs'/job['predictor']/job['arm'];report=_read(directory/'report.json')
                for p,d in report['artifact_sha256'].items():artifacts[(directory/p).relative_to(output).as_posix()]=d
                for p in ('job.json','report.json','final_metrics.json'):artifacts[(directory/p).relative_to(output).as_posix()]=_sha(directory/p)
            summary=dict(status='completed',signature=signature,new_training_jobs_completed=total,
                historical_results_reused=len(contract['references'])+4,results=results,completed_at_utc=_utc(),
                current_invocation_seconds=time.monotonic()-began,cooling=cooling.snapshot() if cooling else None,
                artifact_sha256=artifacts,**FLAGS)
            atomic_json(output/'summary.json',summary)
            atomic_json(output/'progress.json',dict(status='completed',completed=total,total=total,**FLAGS))
            print('Completed:',output/'comparison.csv',flush=True)
            return summary
        except BaseException as error:
            atomic_json(output/'progress.json',dict(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                active_job=active,completed=len(results),total=total,error=f'{type(error).__name__}: {error}',updated_at_utc=_utc(),**FLAGS))
            raise
        finally:
            if cooling:cooling.finish()
            if train is not None:train.close()
            if validation is not None:validation.close()
            for a in banks.values():a._mmap.close()
