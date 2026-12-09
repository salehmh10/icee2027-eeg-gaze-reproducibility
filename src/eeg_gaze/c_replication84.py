"""C71: 84 ordered predictor runs, excluding both unfinished Zuna runs.

check is metadata/hash verification only. Only run invokes the training engines.
"""
from pathlib import Path
from contextlib import ExitStack
import csv
import io
import json
import shutil
import time

import numpy as np
from . import c_replication84_training as fresh
from . import c_replication84_head_training as head
from . import c_replication84_sources as sources
from .c_replication84_data import PREDICTORS, GENERATOR, COUNT, REAL_COUNTS, jobs_in_order, counts, ReplicationDataset
from .c_generator_training import _read, _sha, _require, _signature, _utc, _queue_lock
from .c_generator_control import atomic_json, CoolingBudget
from .development_data import load_development_split

CONFIG='configs/c_replication84_v1.json'
OUTPUT='artifacts/c_replication84_v1'
REPORT='reports/replication84_setup_20261205'
FLAGS=dict(test_arrays_accessed=False,test_evaluated=False,calibration_performed=False,
           generated_samples=0,zuna_training_started=False)
CODE=(CONFIG,'scripts/c_71_predictor_replications.py',
      *(f'src/eeg_gaze/c_replication84{x}.py' for x in ('','_data','_sources','_storage','_training','_head_training')))


def validate_config(config):
    _require(config['new_jobs']==84 and config['excluded_user_ids']==[85,86]
             and config['jobs']==jobs_in_order(), 'Only the 84 requested jobs are allowed')
    _require(config['work_seconds']==3600 and config['rest_seconds']==600
             and config['validation_count']==3009 and config['validation_role']=='real_outer_validation'
             and config['test_evaluation'] is config['calibration'] is config['synthetic_generation'] is False
             and config['output_root']==OUTPUT, 'Queue scope/cooling differs')
    _require(len(config['real_sources'])==12
             and {(r['predictor'],r['seed']) for r in config['real_sources']}==
                 {(p,s) for p in PREDICTORS for s in (11,22,33)}, 'Real-source registry incomplete')


def destination(root, job):
    return Path(root)/OUTPUT/'runs'/f"seed_{job['seed']}"/job['predictor']/job['arm']


def missing_sources(root, config):
    return [dict(predictor=e['predictor'],seed=e['seed'],checkpoint_path=e['checkpoint_path'],
                 archive_path=e['archive_path']) for e in config['real_sources']
            if not (Path(root)/e['checkpoint_path']).is_file()
            or not (Path(root)/e['normalized_report_path']).is_file()]


def prepare(root):
    root=Path(root).resolve()
    config=_read(root/CONFIG)
    validate_config(config)
    return sources.prepare(root,config)


def preflight(root):
    root=Path(root).resolve()
    config=_read(root/CONFIG)
    validate_config(config)
    consumed={}
    def bind(relative, expected=None):
        path=Path(relative)
        path=path if path.is_absolute() else root/path
        _require(path.is_file(), 'Required input missing: '+str(path))
        before=path.stat();value=_sha(path);after=path.stat()
        _require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns), 'Input changed while hashing')
        _require(expected is None or expected==value, 'Frozen input changed: '+str(path))
        consumed[str(relative)]=value
        return value
    for rel,digest in config['parents'].items():bind(rel,digest)
    parent={Path(k).parent.name:_read(root/k)['contract'] for k in config['parents']}
    base=parent['c_g8_predictor_utility_v1']
    historical_head=parent['c_g8_head_warmup_v1']
    for rel,digest in config['consumed_sha256'].items():bind(rel,digest)
    # Include all local Python dependencies, not just the runner, in this new binding.
    for path in sorted((root/'src/eeg_gaze').glob('*.py')):
        rel=path.relative_to(root).as_posix()
        if rel not in consumed:bind(rel)
    for rel in CODE:
        if rel not in consumed:bind(rel)
    bind(config['historical_plan_path'],config['historical_plan_sha256'])
    data=base['data']
    bind(data['archive_path'],base['source_archive_sha256'])
    selection={}
    for ratio in (10,20,30,50):
        pool=(parent['c_g8_real_control_utility_v1']['selection'] if ratio==50 else base['selection'])
        fraction=pool['fractions']['r'+str(ratio)]
        rr=list(fraction['real_rows']);ss=list(fraction['synthetic_rows'])
        _require(len(rr)==REAL_COUNTS[ratio] and len(set(rr))==len(rr)
                 and all(type(i) is int and 0<=i<COUNT for i in rr), 'Invalid historical real rows')
        _require(len(ss)==COUNT-len(rr) and len(set(ss))==len(ss)
                 and all(type(i) is int and 0<=i<COUNT for i in ss), 'Invalid historical synthetic rows')
        selection['r'+str(ratio)]=dict(real_rows=rr,synthetic_rows=ss)
    bank=base['banks'][0]['eeg_path']
    condition_path=(Path(bank).parent.parent/'conditions.npz').as_posix()
    _require(bank in consumed and condition_path in consumed,'Bank/condition hashes missing')
    array=np.load(root/bank,mmap_mode='r',allow_pickle=False)
    _require(array.shape==(COUNT,128,500) and array.dtype==np.float32 and not array.flags.writeable,
             'G8 bank geometry differs')
    array._mmap.close()
    with np.load(root/condition_path,allow_pickle=False) as z:
        conditions={k:z[k].copy() for k in z.files}
    _require(conditions['xy_pixels'].shape==(COUNT,2) and np.isfinite(conditions['xy_pixels']).all()
             and set(conditions['subject_id'])<=set(data['train_subjects']), 'Condition scope differs')
    train=validation=None
    try:
        train=load_development_split(data['archive_path'],root/data['split_dir'],'train')
        validation=load_development_split(data['archive_path'],root/data['split_dir'],'validation')
        _require(len(train)==COUNT and len(validation)==3009
                 and train.indices.tolist()==historical_head['selection']['train_source_indices']
                 and validation.indices.tolist()==historical_head['selection']['validation_source_indices']
                 and sorted(set(train.subject_ids))==data['train_subjects']
                 and sorted(set(validation.subject_ids))==data['validation_subjects']
                 and not set(train.subject_ids)&set(validation.subject_ids),'Outer partitions changed')
    finally:
        if train is not None:train.close()
        if validation is not None:validation.close()
    real_sources=[]
    missing=missing_sources(root,config)
    for e in config['real_sources']:
        for path,key in (('run_path','run_sha256'),('prediction_record','prediction_record_sha256')):
            bind(e[path],e[key])
        if 'transform_path' in e:bind(e['transform_path'],e['transform_sha256'])
        if not (root/e['checkpoint_path']).is_file() or not (root/e['normalized_report_path']).is_file():
            continue
        bind(e['checkpoint_path'],e['checkpoint_sha256'])
        report_sha=bind(e['normalized_report_path'])
        report=_read(root/e['normalized_report_path'])
        _require(report['source_kind']=='historical_real' and report['seed']==e['seed']
                 and report['predictor']==e['predictor'] and report['artifact_sha256']['selected.pt']==e['checkpoint_sha256'],
                 'Normalized real source differs')
        real_sources.append({**e,'report_sha256':report_sha,'selected_epoch':report['selected_epoch']})
    settings={str(s):{p:fresh.settings_for(p,root,s) for p in PREDICTORS} for s in (11,22,33)}
    runtime={p:fresh.runtime(settings['22'][p]) for p in PREDICTORS}
    return dict(config=config,jobs=config['jobs'],data=data,bank_path=bank,condition_path=condition_path,
        selections=selection,selection_sha256=_signature(selection),settings=settings,runtime=runtime,
        validation_binding=base['validation_binding'],source_archive_sha256=base['source_archive_sha256'],
        real_sources=real_sources,missing_sources=missing,storage=historical_head['storage'],
        consumed_sha256=consumed,**FLAGS)


def disk_requirement(root,contract):
    unfinished=[j for j in contract['jobs'] if not (destination(root,j)/'report.json').exists()]
    storage=contract['storage']
    selected=sum(storage[j['predictor']]['selected_bytes'] for j in unfinished)
    resume=max((storage[j['predictor']]['resume_bytes'] for j in unfinished),default=0)
    required=int(1.25*selected+2.3*resume+2*1024**3)
    free=shutil.disk_usage(root).free
    return dict(free_bytes=free,required_bytes=required,sufficient=free>=required,
                policy='remaining selected files + atomic resume overlap + 2 GiB margin')


def check(root):
    root=Path(root).resolve();contract=preflight(root);disk=disk_requirement(root,contract)
    status='missing_sources' if contract['missing_sources'] else ('ready' if disk['sufficient'] else 'insufficient_disk')
    result=dict(status=status,new_jobs=84,excluded_user_ids=[85,86],missing_sources=contract['missing_sources'],
        disk=disk,work_minutes=60,rest_minutes=10,estimated_wall_hours=contract['config']['estimated_wall_hours'],
        estimate_includes_rest=True,validation_samples=3009,validation_role='real_outer_validation',
        models_constructed=0,weights_loaded=0,eeg_rows_decoded=0,optimizer_updates=0,
        existing_output=(root/OUTPUT).exists(),**FLAGS)
    if (root/OUTPUT/'manifest.json').exists():
        saved=_read(root/OUTPUT/'manifest.json')
        _require(saved['contract']==contract and saved['signature']==_signature(contract), 'Existing queue binding differs')
    (root/REPORT).mkdir(parents=True,exist_ok=True)
    atomic_json(root/REPORT/'readiness.json',result)
    return result


def head_inputs(root,contract,job):
    if job['stage']=='head_g8':
        source_job=next(j for j in contract['jobs'] if j['user_id']==job['dependency_id'])
        folder=destination(root,source_job)
        report=_read(folder/'report.json')
        _require(report['binding']['caller']['signature']==_signature(contract)
                 and all(report['binding']['caller'].get(k)==source_job[k]
                         for k in ('user_id','predictor','seed','arm')),
                 'Synthetic dependency belongs to a different queue/job')
        fresh.verify_completed(folder,report['binding'])
        source=dict(predictor=job['predictor'],seed=job['seed'],source_arm=source_job['arm'],
            checkpoint_sha256=report['artifact_sha256']['selected.pt'],selected_epoch=report['selected_epoch'],
            source_signature=report['binding']['caller']['signature'])
        return source,report,folder/'selected.pt',None
    entry=next(e for e in contract['real_sources'] if e['predictor']==job['predictor'] and e['seed']==job['seed'])
    report=_read(root/entry['normalized_report_path'])
    _require(_sha(root/entry['normalized_report_path'])==entry['report_sha256'],'Real source report changed')
    if job['seed']==11:
        matched_path=root/f"artifacts/c_g8_head_warmup_v1/runs/{job['predictor']}/g8_memory_epoch032_head5_to_real/report.json"
    else:
        matched_job=next(j for j in contract['jobs'] if j['user_id']==job['dependency_id'])
        matched_path=destination(root,matched_job)/'report.json'
    matched=_read(matched_path)
    if job['seed']==11:
        relative=matched_path.relative_to(root).as_posix()
        _require(_sha(matched_path)==contract['consumed_sha256'][relative],
                 'Historical matched G8 report changed')
    else:
        _require(matched['binding']['caller']['signature']==_signature(contract)
                 and all(matched['binding']['caller'].get(k)==matched_job[k]
                         for k in ('user_id','predictor','seed','arm')),
                 'Matched G8 continuation belongs to a different queue/job')
        head.verify_completed(matched_path.parent,matched['binding'])
    _require(matched['status']=='completed' and matched['predictor']==job['predictor']
             and matched['seed']==job['seed'] and matched['head_only_epochs']==5,
             'Same-seed G8 continuation must finish before real control')
    budget=matched['full_finetune_epochs']
    _require(type(budget) is int and 1<=budget<=500,'Invalid matched continuation budget')
    source=dict(predictor=job['predictor'],seed=job['seed'],source_arm='real_only_reused',
        checkpoint_sha256=entry['checkpoint_sha256'],selected_epoch=entry['selected_epoch'],
        matched_g8_report=matched_path.relative_to(root).as_posix(),matched_g8_report_sha256=_sha(matched_path),
        matched_full_epochs=budget)
    return source,report,root/entry['checkpoint_path'],budget


def write_results(output,results):
    atomic_json(output/'results.json',dict(results=results,validation_role='real_outer_validation',validation_samples=3009,**FLAGS))
    if results:
        fields=['user_id','seed','predictor','arm','epochs','selected_epoch','coordinate_rmse_mm','mean_euclidean_mm','report_path']
        stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows({k:r[k] for k in fields} for r in results)
        path=output/'results.csv';tmp=path.with_suffix('.csv.tmp')
        tmp.write_text(stream.getvalue(),encoding='utf-8');tmp.replace(path)


def run(root):
    root=Path(root).resolve();config=_read(root/CONFIG);validate_config(config)
    # An explicit user run may restore only its eight required inputs, never an old experiment.
    if missing_sources(root,config):prepare(root)
    contract=preflight(root)
    _require(not contract['missing_sources'],'Source preparation incomplete')
    output=root/OUTPUT;signature=_signature(contract)
    with ExitStack() as stack:
        # Same locks as existing queues: refuse overlap with unfinished C70/C68.
        stack.enter_context(_queue_lock(root/'artifacts/c_zuna_head_warmup_v1'))
        stack.enter_context(_queue_lock(root/'artifacts/c_g8_head_warmup_v1'))
        stack.enter_context(_queue_lock(output))
        if (output/'manifest.json').exists():
            _require(_read(output/'manifest.json')==dict(signature=signature,contract=contract), 'Frozen queue changed')
        else:
            _require({p.name for p in output.iterdir()}=={'queue.lock'}, 'Unbound existing output')
            _require(disk_requirement(root,contract)['sufficient'], 'Insufficient output/resume space')
            atomic_json(output/'manifest.json',dict(signature=signature,contract=contract))
        for rel in CODE:
            target=output/'source_snapshot'/rel
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/rel,target)
            _require(_sha(target)==contract['consumed_sha256'][rel],'Source snapshot changed')
        atomic_json(output/'queue_plan.json',dict(jobs=contract['jobs'],excluded_user_ids=[85,86]))
        cooling=CoolingBudget(output/'cooling.json',work_seconds=3600,rest_seconds=600)
        data=contract['data'];train=validation=bank=None;results=[];active=None
        try:
            train=load_development_split(data['archive_path'],root/data['split_dir'],'train')
            validation=load_development_split(data['archive_path'],root/data['split_dir'],'validation')
            bank=np.load(root/contract['bank_path'],mmap_mode='r',allow_pickle=False)
            with np.load(root/contract['condition_path'],allow_pickle=False) as z:
                conditions={k:z[k].copy() for k in z.files}
            for position,job in enumerate(contract['jobs'],1):
                active=job
                _require(disk_requirement(root,contract)['sufficient'],'Free space fell below remaining queue requirement')
                view=ReplicationDataset(train,bank,conditions,job['arm'],contract['selections'])
                caller=dict(signature=signature,**job,validation_binding=contract['validation_binding'],
                    source_archive_sha256=contract['source_archive_sha256'],selection_sha256=contract['selection_sha256'])
                args=dict(predictor=job['predictor'],train_data=view,validation_data=validation,
                    destination=destination(root,job),binding=caller,
                    asset_dir=root/'assets/research_routes/vit_base_patch16_224',cooling=cooling)
                print(f"Replication {position}/84 | original ID {job['user_id']} | seed {job['seed']} | {job['predictor']} | {job['arm']}",flush=True)
                atomic_json(output/'progress.json',dict(status='running',active_job=job,completed=len(results),total=84,**FLAGS))
                if job['stage']=='fresh':
                    report=fresh.run_job(**args,settings=contract['settings'][str(job['seed'])][job['predictor']])
                else:
                    source,source_report,checkpoint,budget=head_inputs(root,contract,job)
                    caller['source']=source
                    settings=head.settings_for(job['predictor'],root,job['seed'],job['arm'],full_budget=budget)
                    report=head.run_job(**args,settings=settings,source_checkpoint=checkpoint,source_report=source_report)
                    _require(_sha(checkpoint)==source['checkpoint_sha256'],'Source weights changed during continuation')
                results.append(dict(user_id=job['user_id'],seed=job['seed'],predictor=job['predictor'],arm=job['arm'],
                    epochs=report['epoch'],selected_epoch=report['selected_epoch'],
                    coordinate_rmse_mm=report['metrics']['coordinate_rmse_mm'],mean_euclidean_mm=report['metrics']['mean_euclidean_mm'],
                    report_path=(destination(root,job)/'report.json').relative_to(root).as_posix(),
                    report_sha256=_sha(destination(root,job)/'report.json')))
                write_results(output,results)
            cooling.finish()
            summary=dict(status='completed',signature=signature,completed=84,excluded_user_ids=[85,86],results=results,
                validation_role='real_outer_validation',validation_samples=3009,cooling=cooling.snapshot(),completed_at_utc=_utc(),**FLAGS)
            atomic_json(output/'summary.json',summary);atomic_json(output/'progress.json',summary)
            return summary
        except BaseException as exc:
            atomic_json(output/'progress.json',dict(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                active_job=active,completed=len(results),total=84,error=f'{type(exc).__name__}: {exc}',updated_at_utc=_utc(),**FLAGS))
            raise
        finally:
            cooling.finish()
            if train is not None:train.close()
            if validation is not None:validation.close()
            if bank is not None:bank._mmap.close()
