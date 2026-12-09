"""12 fresh full-real + full-synthetic runs; reuse eight completed controls.

Three selected production banks are read-only. Historical G1-G4 augmentation
timings inform estimates; full-real/duplicated-real controls are never retrained.
No bank generation, restoration, test evaluation, calibration or environment edit.
"""
from contextlib import ExitStack
from pathlib import Path
import csv
import io
import math
import os
import shutil
import time

import numpy as np

from . import c_predictor_utility as legacy
from . import c_g5_predictor_utility as previous
from . import c_full_augmentation_training as engine
from .c_full_augmentation_data import COUNT, TOTAL, PREDICTORS, GENERATORS, FullAugmentationDataset, arm_specs, jobs_in_order
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_generator_control import atomic_json, CoolingBudget
from .c_ratio_data import load_real_metadata, _checked_metadata
from .c_zuna_predictor_utility import inspect_progress
from .development_data import load_development_split
from .research_final_metrics import score_final_prediction

CONFIG = 'configs/c_full_augmentation_utility_v1.json'
OUTPUT = 'artifacts/c_full_augmentation_utility_v1'
REPORT = 'reports/full_augmentation_setup_20261127'
PARENT = 'artifacts/c_zuna_predictor_utility_v1'
CODE = (CONFIG, 'scripts/c_64_train_full_augmentation.py',
        'src/eeg_gaze/c_full_augmentation_data.py', 'src/eeg_gaze/c_full_augmentation_training.py',
        'src/eeg_gaze/c_full_augmentation_utility.py')
FLAGS = dict(test_arrays_accessed=False, test_evaluated=False, calibration_performed=False,
             generated_samples=0, full_real_reference_retrained=False, duplicated_real_reference_retrained=False,
             historical_augmentation_retrained=False)


def _score_saved(root, row, baselines, geometry, bind):
    path = row['report_path']
    bind(path, row['training_report_sha256'])
    report = _read(root/path)
    pred = (Path(path).parent/'validation_predictions.npz').as_posix()
    bind(pred, row['prediction_sha256'])
    _require(report['status'] == 'completed' and report['training_finished']
             and report['artifact_sha256']['validation_predictions.npz'] == row['prediction_sha256']
             and report['binding']['train_count'] == TOTAL
             and report['selected_epoch'] == row['selected_epoch']
             and report['seed'] == row['seed'] == 11, 'Historical full-size result differs')
    _require(not report['test_arrays_accessed'] and not report['test_evaluated'], 'Historical TEST use')
    with np.load(root/pred,allow_pickle=False) as z, np.load(root/baselines[row['predictor']]['prediction_path'],allow_pickle=False) as b:
        _require(all(np.array_equal(z[k],b[k]) for k in ('targets_xy','subject_ids','source_indices')),
                 'Historical validation alignment differs')
        metrics = score_final_prediction(z['predicted_xy'],z['targets_xy'],z['subject_ids'].tolist(),
                                         pixels_per_mm=2.,geometry=geometry)
    legacy._same_metrics(metrics,row['metrics'])
    legacy._same_metrics(metrics,report['metrics'])
    expected = 'last' if row['predictor']=='pyramidal_cnn' else 'best'
    _require(row['checkpoint_policy'] == report['selected_checkpoint_policy'] == expected,
             'Historical checkpoint policy differs')
    return report


def estimate(timing):
    """Use same-size historical R100+S100 jobs, not generation throughput."""
    per = {}
    for p in PREDICTORS:
        records = [r for r in timing if r['predictor']==p and r['arm'].startswith('real_plus_g')]
        _require(len(records)==4, 'Expected four historical same-size timing observations')
        values = [r['epoch_active_seconds'] for r in records]
        per[p] = dict(jobs=3, central_active_seconds=3*float(np.median(values)),
                      low_active_seconds=3*min(values), high_active_seconds=3*max(values),
                      source_epochs=[r['epochs'] for r in records])
    result = dict(by_predictor=per, sources=timing, overhead_multiplier=1.10)
    for label in ('central','low','high'):
        active=sum(v[f'{label}_active_seconds'] for v in per.values())*1.10
        rests=max(0,math.floor((active-1e-9)/3600))
        result[f'{label}_active_hours']=active/3600
        result[f'{label}_wall_hours']=(active+rests*600)/3600
    result['caveat']='Same 27586-row historical jobs; 10% setup/checkpoint allowance plus hourly rest. Early stopping and I/O can differ; this is not a bound.'
    return result


def inventory(root, config):
    entries=[dict(generator=b['generator'],samples=COUNT,local=(root/b['root']/'bank/eeg.npy').is_file(),
                  path=b['root']+'/bank/eeg.npy',new_jobs=4) for b in config['banks']]
    g7='artifacts/c_generator_g7_sampling_v1/production/best_denoising/bank/eeg.npy'
    entries.append(dict(generator='g7_epoch099',samples=COUNT,local=(root/g7).is_file(),
                        path=g7,new_jobs=0,excluded_by_user=True))
    for source in ('artifacts/c_population_utility_v1','artifacts/c_g5_predictor_utility_v1'):
        for b in _read(root/source/'manifest.json')['contract']['banks']:
            entries.append(dict(generator=b['generator'],samples=COUNT,local=(root/b['eeg_path']).is_file(),
                path=b['eeg_path'],new_jobs=0,
                historical_full_augmentation_complete=b['generator'] in ('g1','g2','g3','g4'),
                archive_location_recorded='F:/sharif/project/eeg-gaze-conditioned-diffusion/'+b['eeg_path'],
                archive_currently_verified=False))
    return entries


def preflight(root):
    root=Path(root).resolve()
    config=_read(root/CONFIG)
    fixed=dict(schema_version=1,seed=11,predictors=list(PREDICTORS),new_jobs=12,
        real_count=COUNT,synthetic_count=COUNT,total_count=TOTAL,validation_samples=3009,
        output_root=OUTPUT,report_root=REPORT,work_seconds=3600,rest_seconds=600,test_evaluation=False,calibration=False)
    _require(all(type(config.get(k)) is type(v) and config[k]==v for k,v in fixed.items()), 'Full-augmentation config differs')
    _require([b['generator'] for b in config['banks']]==list(GENERATORS), 'Expected three selected production banks')
    consumed={}
    def bind(relative, expected=None):
        path=legacy._path(root,relative)
        if relative not in consumed:
            before=path.stat()
            consumed[relative]=_sha(path)
            after=path.stat()
            _require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Input changed while hashing')
        _require(expected is None or consumed[relative]==expected, f'Frozen input changed: {relative}')
        return consumed[relative]
    _require(set(config['reference_sources']) == {PARENT,'artifacts/c_predictor_utility_sf_min30_v1','artifacts/c_population_utility_v1'},
             'Reference registry changed')
    for folder, hashes in config['reference_sources'].items():
        for name,digest in hashes.items(): bind(f'{folder}/{name}',digest)
    parent=_read(root/PARENT/'manifest.json')
    old=parent['contract']
    completed=_read(root/PARENT/'summary.json')
    _require(completed['status']=='completed' and completed['new_training_jobs_completed']==16
             and parent['signature']==completed['signature']==_signature(old), 'Completed ZUNA protocol changed')
    # Bind shared numerical code/assets and split proofs, without requiring archived weights/banks.
    for path,digest in old['consumed_sha256'].items():
        if path.startswith(('src/','scripts/','configs/','assets/','provenance/','requirements',
                            'artifacts/a0_20261022/','artifacts/c_generator_split_v1/',
                            'artifacts/c_generator_normalization_v1/')):
            bind(path,digest)
    for path in CODE: bind(path)
    settings={p:engine.settings_for(p,root) for p in PREDICTORS}
    runtime={p:engine.runtime(settings[p]) for p in PREDICTORS}
    _require(settings==old['settings'] and runtime==old['runtime'], 'Historical settings/runtime changed')
    baselines=old['baselines']
    for p,b in baselines.items():
        record_path=b['record_path']
        bind(record_path,old['consumed_sha256'][record_path])
        record=_read(root/record_path)
        bind(b['prediction_path'],record['prediction_sha256'])
        _require(record['split']=='validation' and b['seed']==11 and b['real_count']==COUNT, 'Wrong full-real reference')
        with np.load(root/b['prediction_path'],allow_pickle=False) as z:
            metrics=score_final_prediction(z['predicted_xy'],z['targets_xy'],z['subject_ids'].tolist(),pixels_per_mm=2.,geometry=old['geometry'])
        legacy._same_metrics(metrics,b['metrics'])
    references,timing=[],[]
    wanted={'real_duplicate',*[f'real_plus_g{i}' for i in range(1,5)]}
    for folder in ('artifacts/c_predictor_utility_sf_min30_v1','artifacts/c_population_utility_v1'):
        saved=_read(root/folder/'summary.json')
        _require(saved['status']=='completed','Historical augmentation is incomplete')
        for row in saved['results']:
            if row['arm'] not in wanted: continue
            report=_score_saved(root,row,baselines,old['geometry'],bind)
            _require(report['binding']['caller']['validation_binding']==old['validation_binding'], 'Reference validation binding changed')
            expected=dict(settings[row['predictor']])
            if row['arm']=='real_duplicate' and row['predictor']=='sf_raw': expected['minimum_epochs']=0
            _require(report['binding']['settings']==expected, 'Historical augmentation settings differ')
            duplicate=row['arm']=='real_duplicate'
            _require((row['real_count'],row['synthetic_count']) == ((TOTAL,0) if duplicate else (COUNT,COUNT)), 'Historical arm size differs')
            if duplicate:
                references.append(dict(row,status='reused',family='real_duplicate',generator=None,training_steps_this_run=0))
            timing.append(dict(predictor=row['predictor'],arm=row['arm'],epochs=report['epoch'],
                epoch_active_seconds=report['epoch_active_seconds'],report_path=row['report_path']))
    _require(len(references)==4 and len({(r['predictor'],r['arm']) for r in references})==4, 'Expected four duplicated-real controls')
    integrity={}
    common=None
    for b in config['banks']:
        folder=b['root']
        for name,digest in b['metadata_sha256'].items(): bind(f'{folder}/{name}',digest)
        m,s,result,meta=[_read(root/folder/name) for name in ('manifest.json','summary.json','bank/result.json','conditions.json')]
        _require(m['signature']==s['signature']==b['signature']==_signature(m['contract'])
                 and s['status']=='completed' and s['mode']=='production'
                 and s['bank']==result and result['identity']==b['identity'], 'Incomplete/substituted production bank')
        _require(meta['sha256']==consumed[f'{folder}/conditions.npz'], 'Condition hash changed')
        conditions=legacy._conditions(root/folder)
        if common is None: common=conditions
        _require(set(conditions)==set(common) and all(np.array_equal(v,common[k]) for k,v in conditions.items()),
                 'Banks must have identical ordered continuous gaze/subject conditions')
        print(f'Checking full production bank: {b["generator"]} / {COUNT} rows...',flush=True)
        check=inspect_progress(root/folder/'bank',b['identity'])
        _require(check['complete'] and check['samples']==COUNT and check['eeg_sha256']==b['eeg_sha256'], 'Bank incomplete or changed')
        integrity[b['generator']]=check
        consumed[f'{folder}/bank/eeg.npy']=check['eeg_sha256']
    train=validation=None
    try:
        data=old['data']
        train=load_development_split(data['archive_path'],root/data['split_dir'],'train')
        validation=load_development_split(data['archive_path'],root/data['split_dir'],'validation')
        _require(len(train)==COUNT and len(validation)==3009 and not set(train.subject_ids)&set(validation.subject_ids), 'Real split differs')
        validation_binding=_signature(dict(indices=validation.indices.tolist(),subjects=list(validation.subject_ids)))
        _require(validation_binding==old['validation_binding'],'Validation identity changed')
        metadata=load_real_metadata(root,train)
        _checked_metadata(metadata,common)
        # Constructor verifies metadata and shape, without fetching a real EEG row.
        bank=np.load(root/config['banks'][0]['root']/'bank/eeg.npy',mmap_mode='r',allow_pickle=False)
        try: FullAugmentationDataset(train,{GENERATORS[0]:bank},common,arm_specs()[0]['id'],metadata)
        finally: bank._mmap.close()
        selection=dict(mode='all_outer_train_once_then_all_bank_rows_once',real_positions=[0,COUNT],
                       synthetic_positions=[0,COUNT],total=TOTAL,loader_shuffle=True,
                       real_source_indices=train.indices.tolist(),conditions_sha256=meta['sha256'])
    finally:
        if train is not None: train.close()
        if validation is not None: validation.close()
    storage={}
    for p in PREDICTORS:
        evidence=old['config']['storage_evidence'][p]
        bind(evidence['report_path'],evidence['report_sha256'])
        r=_read(root/evidence['report_path'])
        _require(r['parameter_count']*4<=evidence['selected_bytes'] and r['predictor']==p, 'Storage evidence differs')
        storage[p]=dict(selected_bytes=evidence['selected_bytes']+8*1024**2,
            resume_bytes=4*evidence['selected_bytes']+16*1024**2,
            source_report=evidence['report_path'])
    return dict(schema_version=1,config=config,banks=config['banks'],inventory=inventory(root,config),
        settings=settings,runtime=runtime,data=old['data'],source_archive_sha256=old['source_archive_sha256'],
        baselines=baselines,references=references,geometry=old['geometry'],validation_binding=validation_binding,
        selection=selection,selection_sha256=_signature(selection),jobs=jobs_in_order(),arms=arm_specs(),
        estimate=estimate(timing),integrity=integrity,storage=storage,consumed_sha256=consumed,
        code_sha256={p:d for p,d in consumed.items() if p.startswith(('src/','scripts/','configs/'))},
        cooling=dict(enabled=True,work_seconds=3600,rest_seconds=600),**FLAGS)


def disk_requirement(root,contract):
    """Peak live files: completed selected weights + two atomic resume copies.

    One resume contains current weights, best weights and two Adam moments.
    No old output is removed. Existing first-pending-job files already consume
    free space and are credited only within this new queue's own directory.
    """
    retained=peak=0
    pending=[]
    for j in contract['jobs']:
        directory=Path(root)/OUTPUT/'runs'/j['predictor']/j['arm']
        if not (directory/'report.json').exists(): pending.append((j,directory))
    for j,_ in pending:
        s=contract['storage'][j['predictor']]
        peak=max(peak,retained+max(2*s['resume_bytes'],s['resume_bytes']+s['selected_bytes']))
        retained+=s['selected_bytes']+2*1024**2
    peak=max(peak,retained)
    existing=0
    if pending:
        directory=pending[0][1]
        existing=sum((directory/n).stat().st_size for n in ('last.pt','last.pt.tmp','selected.pt') if (directory/n).is_file())
    reserve=256*1024**2 if pending else 0
    required=max(0,peak-existing)+reserve
    free=shutil.disk_usage(root).free
    return dict(free_bytes=free,required_free_bytes=required,sufficient=free>=required,
        peak_new_output_bytes=peak,existing_active_checkpoint_bytes=existing,spare_bytes=reserve,
        remaining_jobs=len(pending),remaining_selected_and_report_bytes=retained,
        policy='Sequential peak including both atomic checkpoint copies; no RAM wait and no historical deletion.')


def readiness(root):
    root=Path(root).resolve()
    contract=preflight(root)
    path=root/OUTPUT/'manifest.json'
    if path.exists(): _require(_read(path)==dict(signature=_signature(contract),contract=contract),'Existing queue contract changed')
    disk=disk_requirement(root,contract)
    result=dict(status='ready' if disk['sufficient'] else 'insufficient_disk',new_jobs=12,
        historical_results_reused=8,final_comparison_rows=20,arms=contract['arms'],jobs=contract['jobs'],
        inventory=contract['inventory'],integrity=contract['integrity'],disk=disk,
        estimate={k:v for k,v in contract['estimate'].items() if k!='sources'},
        output=str(root/OUTPUT),validation_samples=3009,validation_role='real_outer_validation',
        training_steps=0,models_constructed=0,real_eeg_rows_read=0,**FLAGS)
    atomic_json(root/REPORT/'readiness.json',result)
    return result


def write_comparison(output,contract,results):
    rows=[dict(b,predictor=p,generator=None,family='full_real') for p,b in contract['baselines'].items()]
    rows.extend(contract['references'])
    rows.extend(results)
    duplicate={r['predictor']:r for r in contract['references'] if r['arm']=='real_duplicate'}
    fields=['predictor','arm','generator','status','real_count','synthetic_count','train_count',
            'selected_epoch','coordinate_rmse_mm','mean_euclidean_mm','hit_rate_50mm_percent',
            'delta_vs_full_real_mm','delta_vs_real_duplicate_mm']
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=fields)
    writer.writeheader()
    flat=[]
    for r in rows:
        v={k:r.get(k) for k in fields}
        v.update({k:r['metrics'][k] for k in ('coordinate_rmse_mm','mean_euclidean_mm','hit_rate_50mm_percent')})
        p=r['predictor']
        v['delta_vs_full_real_mm']=v['coordinate_rmse_mm']-contract['baselines'][p]['metrics']['coordinate_rmse_mm']
        v['delta_vs_real_duplicate_mm']=v['coordinate_rmse_mm']-duplicate[p]['metrics']['coordinate_rmse_mm']
        writer.writerow(v)
        flat.append(v)
    legacy._atomic_text(output/'comparison.csv',stream.getvalue())
    atomic_json(output/'comparison.json',dict(validation_role='real_outer_validation',sample_count=3009,
        metric='coordinate_rmse_mm',seed=11,rows=flat,
        real_duplicate_definition='The same 13793 real rows repeated twice, not 27586 independent real windows.',**FLAGS))


def verify_completed(output,summary,signature):
    _require(summary['status']=='completed' and summary['signature']==signature
        and summary['new_training_jobs_completed']==12
        and [{k:r[k] for k in ('predictor','arm')} for r in summary['results']]==jobs_in_order(), 'Invalid full-augmentation completion')
    for relative,digest in summary['artifact_sha256'].items():
        _require(_sha(legacy._path(output,relative))==digest,'Completed artifact changed')


def run(root):
    root=Path(root).resolve()
    # Acquiring producer locks does not resume generation.
    with ExitStack() as stack:
        for b in _read(root/CONFIG)['banks']: stack.enter_context(_queue_lock(root/b['root']))
        contract=preflight(root)
        stack.enter_context(_queue_lock(root/OUTPUT))
        return _run_locked(root,root/OUTPUT,contract)


def _run_locked(root,output,contract):
    _require(set(contract['integrity'])==set(GENERATORS) and all(
        v['complete'] and v['samples']==COUNT for v in contract['integrity'].values()), 'Three complete banks required before training')
    signature=_signature(contract)
    manifest=dict(signature=signature,contract=contract)
    path=output/'manifest.json'
    if path.exists(): _require(_read(path)==manifest,'Existing full-augmentation contract changed')
    if (output/'summary.json').exists():
        _require(path.exists(),'Missing completed manifest')
        summary=_read(output/'summary.json')
        verify_completed(output,summary,signature)
        print('All 12 full-augmentation jobs complete; no training restarted.',flush=True)
        return summary
    disk=disk_requirement(root,contract)
    _require(disk['sufficient'],f'Need {disk["required_free_bytes"]/1024**3:.2f} GiB free for remaining checkpoint/output peak')
    if not path.exists():
        _require({p.name for p in output.iterdir()}<={'queue.lock'},'Unbound augmentation output')
        atomic_json(path,manifest)
    for relative,digest in contract['code_sha256'].items():
        target=output/'source_snapshot'/relative
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            temp=target.with_name(target.name+'.copying')
            shutil.copy2(root/relative,temp)
            _require(_sha(temp)==digest,'Source changed while snapshotting')
            os.replace(temp,target)
        _require(_sha(target)==digest,'Source snapshot changed')
    for name in ('selection','baselines','references','estimate','inventory','integrity'):
        atomic_json(output/(name+'.json'),contract[name])
    atomic_json(output/'queue_plan.json',dict(signature=signature,jobs=contract['jobs'],arms=contract['arms']))
    cooling=CoolingBudget(output/'cooling.json',3600,600)
    train=validation=None
    results,active,began=[],None,time.monotonic()
    try:
        data=contract['data']
        train=load_development_split(data['archive_path'],root/data['split_dir'],'train')
        validation=load_development_split(data['archive_path'],root/data['split_dir'],'validation')
        metadata=load_real_metadata(root,train)
        banks={b['generator']:b for b in contract['banks']}
        for number,job in enumerate(contract['jobs'],1):
            active=job
            cooling.check()
            # Recheck actual disk space between jobs; no waiting loop or file deletion.
            disk=disk_requirement(root,contract)
            _require(disk['sufficient'],'Disk space no longer covers remaining atomic checkpoint peak')
            print(f'Full augmentation {number}/12: {job["predictor"]} / {job["arm"]}; 13793 real + 13793 synthetic.',flush=True)
            atomic_json(output/'progress.json',dict(status='running',active_job=job,completed=len(results),total=12,**FLAGS))
            generator=job['arm'].removeprefix('real_plus_')
            entry=banks[generator]
            conditions=legacy._conditions(root/entry['root'])
            bank=np.load(root/entry['root']/'bank/eeg.npy',mmap_mode='r',allow_pickle=False)
            try:
                view=FullAugmentationDataset(train,{generator:bank},conditions,job['arm'],metadata)
                binding=dict(signature=signature,predictor=job['predictor'],arm=job['arm'],seed=11,
                    selection_sha256=contract['selection_sha256'],validation_binding=contract['validation_binding'],
                    train_count=TOTAL,source_archive_sha256=contract['source_archive_sha256'])
                report=engine.run_job(predictor=job['predictor'],train_data=view,validation_data=validation,
                    destination=output/'runs'/job['predictor']/job['arm'],settings=contract['settings'][job['predictor']],
                    binding=binding,asset_dir=root/'assets/research_routes/vit_base_patch16_224',cooling=cooling)
                results.append(previous.score_job(root,output,contract,job,report))
            finally: bank._mmap.close()
            write_comparison(output,contract,results)
        cooling.finish()
        for relative,digest in contract['consumed_sha256'].items():
            _require(_sha(legacy._path(root,relative))==digest,f'Input changed during queue: {relative}')
        names=['selection.json','baselines.json','references.json','estimate.json','inventory.json',
               'integrity.json','queue_plan.json','comparison.csv','comparison.json']
        artifacts={n:_sha(output/n) for n in names}
        for job in contract['jobs']:
            directory=output/'runs'/job['predictor']/job['arm']
            report=_read(directory/'report.json')
            for name,digest in report['artifact_sha256'].items(): artifacts[(directory/name).relative_to(output).as_posix()]=digest
            for name in ('job.json','report.json','final_metrics.json'): artifacts[(directory/name).relative_to(output).as_posix()]=_sha(directory/name)
        summary=dict(status='completed',signature=signature,new_training_jobs_completed=12,historical_results_reused=8,
            comparison_rows=20,results=results,validation_role='real_outer_validation',validation_samples=3009,
            completed_at_utc=_utc(),current_invocation_seconds=time.monotonic()-began,cooling=cooling.snapshot(),
            artifact_sha256=artifacts,**FLAGS)
        atomic_json(output/'summary.json',summary)
        atomic_json(output/'progress.json',dict(status='completed',completed=12,total=12,**FLAGS))
        return summary
    except BaseException as error:
        atomic_json(output/'progress.json',dict(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
            active_job=active,completed=len(results),total=12,error=f'{type(error).__name__}: {error}',updated_at_utc=_utc(),**FLAGS))
        raise
    finally:
        cooling.finish()
        if train is not None: train.close()
        if validation is not None: validation.close()
