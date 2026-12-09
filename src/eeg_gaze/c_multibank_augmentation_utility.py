"""Four fresh predictors on real TRAIN plus G6, G8 v2 and ZUNA, each in full.
Frozen numerical training is reused through a versioned arm adapter.
"""
from contextlib import ExitStack
from pathlib import Path
from copy import deepcopy
import csv
import io
import math
import os
import shutil
import time
import numpy as np
from . import c_full_augmentation_utility as parent
from . import c_predictor_utility as legacy
from . import c_g5_predictor_utility as previous
from . import c_multibank_augmentation_training as engine
from .c_multibank_augmentation_data import COUNT, TOTAL, ARM, PREDICTORS, GENERATORS, MultibankAugmentationDataset, arm_specs, jobs_in_order
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_generator_control import atomic_json, CoolingBudget
from .c_ratio_data import load_real_metadata
from .development_data import load_development_split

CONFIG = 'configs/c_multibank_augmentation_utility_v1.json'
OUTPUT = 'artifacts/c_multibank_augmentation_utility_v1'
REPORT = 'reports/multibank_augmentation_setup_20261128'
PARENT = parent.OUTPUT
CODE = (CONFIG, 'scripts/c_66_train_multibank_augmentation.py',
        'src/eeg_gaze/c_multibank_augmentation_data.py',
        'src/eeg_gaze/c_multibank_augmentation_training.py',
        'src/eeg_gaze/c_multibank_augmentation_utility.py',
        'scripts/c_14_train_ratios_compatible.py')
FLAGS = dict(parent.FLAGS)


def estimate(root, summary):
    """Double observed TRAIN time, keep validation time, use observed stopping epochs."""
    sources, per = [], {}
    for row in summary['results']:
        report=_read(Path(root)/row['report_path'])
        train=sum(h['train_seconds'] for h in report['history'])
        validation=sum(h['validation_seconds'] for h in report['history'])
        sources.append(dict(predictor=row['predictor'],generator=row['generator'],
            report_path=row['report_path'],epochs=report['epoch'],train_seconds=train,
            validation_seconds=validation,scaled_active_seconds=2*train+validation))
    for p in PREDICTORS:
        rows=[r for r in sources if r['predictor']==p]
        _require(len(rows)==3, 'Expected three completed timing observations per predictor')
        values=[r['scaled_active_seconds'] for r in rows]
        per[p]=dict(jobs=1,central_active_seconds=float(np.median(values)),
            low_active_seconds=min(values),high_active_seconds=max(values),
            source_epochs=[r['epochs'] for r in rows])
    result=dict(by_predictor=per,sources=sources,overhead_multiplier=1.10,
        sample_multiplier=2,attempted_updates_per_epoch=math.ceil(TOTAL/64))
    for label in ('central','low','high'):
        active=sum(v[f'{label}_active_seconds'] for v in per.values())*1.10
        rests=max(0,math.floor((active-1e-9)/3600))
        result[f'{label}_active_hours']=active/3600
        result[f'{label}_wall_hours']=(active+rests*600)/3600
    result['caveat']='Observed 12 runs on this host; twice the TRAIN rows, unchanged validation, 10% setup/checkpoint allowance and hourly 10-minute rest. Epochs until stopping and cache/paging throughput can change; range is not a bound.'
    return result


def preflight(root):
    root=Path(root).resolve()
    config=_read(root/CONFIG)
    fixed=dict(schema_version=1,seed=11,predictors=list(PREDICTORS),new_jobs=4,
        real_count=COUNT,synthetic_count=3*COUNT,total_count=TOTAL,per_bank_count=COUNT,
        validation_samples=3009,output_root=OUTPUT,report_root=REPORT,
        work_seconds=3600,rest_seconds=600,test_evaluation=False,calibration=False,
        arm=ARM,mix_policy='all_rows_once_from_each_of_four_sources')
    _require(all(type(config.get(k)) is type(v) and config[k]==v for k,v in fixed.items()),
             'Four-source configuration differs')
    expected={f'{PARENT}/{n}' for n in ('manifest.json','summary.json')}
    _require(set(config['reference_sources'])==expected, 'Parent reference registry differs')
    for path,digest in config['reference_sources'].items():
        _require(_sha(root/path)==digest,'Completed parent changed: '+path)
    manifest=_read(root/PARENT/'manifest.json')
    summary=_read(root/PARENT/'summary.json')
    # Independently revalidate bank hashes/commits/conditions, real TRAIN metadata,
    # historical controls, source hashes and exact runtime. No model construction.
    old=parent.preflight(root)
    _require(manifest==dict(signature=_signature(old),contract=old), 'Frozen parent protocol differs')
    parent.verify_completed(root/PARENT,summary,manifest['signature'])
    _require(config['banks']==old['banks'], 'Only the three completed parent banks are accepted')
    settings={p:engine.settings_for(p,root) for p in PREDICTORS}
    runtime={p:engine.runtime(settings[p]) for p in PREDICTORS}
    _require(settings==old['settings'] and runtime==old['runtime'], 'Predictor protocol changed')
    contract=deepcopy(old)
    consumed=contract['consumed_sha256']
    for path,digest in config['reference_sources'].items(): consumed[path]=digest
    # References will be reused, never trained. Bind the evidence used in timing and scoring.
    for row in summary['results']:
        relative=row['report_path']
        _require(_sha(root/relative)==row['training_report_sha256'],'Parent report changed')
        consumed[relative]=row['training_report_sha256']
        prediction=(Path(relative).parent/'validation_predictions.npz').as_posix()
        _require(_sha(root/prediction)==row['prediction_sha256'],'Parent prediction changed')
        consumed[prediction]=row['prediction_sha256']
    for path in CODE: consumed[path]=_sha(root/path)
    selection=dict(mode='all_rows_once_from_each_of_four_sources',
        block_order=['real',*GENERATORS],rows_per_block=COUNT,total=TOTAL,
        real_positions=[0,COUNT],synthetic_positions={g:[(i+1)*COUNT,(i+2)*COUNT] for i,g in enumerate(GENERATORS)},
        positions_are_half_open=True,loader_shuffle=True,source_weights=[0.25]*4,
        real_source_indices=old['selection']['real_source_indices'],
        conditions_sha256=old['selection']['conditions_sha256'])
    references=deepcopy(old['references'])+[dict(r,status='reused',training_steps_this_run=0) for r in summary['results']]
    contract.update(config=config,parent_signature=manifest['signature'],settings=settings,runtime=runtime,
        selection=selection,selection_sha256=_signature(selection),references=references,
        jobs=jobs_in_order(),arms=arm_specs(),estimate=estimate(root,summary),
        inventory=[dict(generator=g,samples=COUNT,new_combined_jobs=4,used_in_full=True) for g in GENERATORS],
        code_sha256={p:d for p,d in consumed.items() if p.startswith(('src/','scripts/','configs/'))})
    # Exercise the actual combined constructor without reading an EEG row.
    train=None
    try:
        train=load_development_split(old['data']['archive_path'],root/old['data']['split_dir'],'train')
        metadata=load_real_metadata(root,train)
        conditions=legacy._conditions(root/config['banks'][0]['root'])
        with ExitStack() as stack:
            banks={}
            for entry in config['banks']:
                bank=np.load(root/entry['root']/'bank/eeg.npy',mmap_mode='r',allow_pickle=False)
                stack.callback(bank._mmap.close)
                banks[entry['generator']]=bank
            view=MultibankAugmentationDataset(train,banks,conditions,ARM,metadata)
            _require(len(view)==TOTAL, 'Combined view length differs')
    finally:
        if train is not None: train.close()
    return contract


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
    result=dict(status='ready' if disk['sufficient'] else 'insufficient_disk',new_jobs=4,
        historical_results_reused=20,final_comparison_rows=24,arms=contract['arms'],jobs=contract['jobs'],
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
        and summary['new_training_jobs_completed']==4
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
        print('All 4 multibank-augmentation jobs complete; no training restarted.',flush=True)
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
            print(f'Multibank augmentation {number}/4: {job["predictor"]} / {job["arm"]}; 13793 real + 3 x 13793 synthetic = 55172 rows.',flush=True)
            atomic_json(output/'progress.json',dict(status='running',active_job=job,completed=len(results),total=4,**FLAGS))
            conditions=legacy._conditions(root/banks[GENERATORS[0]]['root'])
            with ExitStack() as bank_stack:
                opened={}
                for g in GENERATORS:
                    bank=np.load(root/banks[g]['root']/'bank/eeg.npy',mmap_mode='r',allow_pickle=False)
                    bank_stack.callback(bank._mmap.close)
                    opened[g]=bank
                view=MultibankAugmentationDataset(train,opened,conditions,job['arm'],metadata)
                binding=dict(signature=signature,predictor=job['predictor'],arm=job['arm'],seed=11,
                    selection_sha256=contract['selection_sha256'],validation_binding=contract['validation_binding'],
                    train_count=TOTAL,source_archive_sha256=contract['source_archive_sha256'])
                report=engine.run_job(predictor=job['predictor'],train_data=view,validation_data=validation,
                    destination=output/'runs'/job['predictor']/job['arm'],settings=contract['settings'][job['predictor']],
                    binding=binding,asset_dir=root/'assets/research_routes/vit_base_patch16_224',cooling=cooling)
                results.append(previous.score_job(root,output,contract,job,report))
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
        summary=dict(status='completed',signature=signature,new_training_jobs_completed=4,historical_results_reused=20,
            comparison_rows=24,results=results,validation_role='real_outer_validation',validation_samples=3009,
            completed_at_utc=_utc(),current_invocation_seconds=time.monotonic()-began,cooling=cooling.snapshot(),
            artifact_sha256=artifacts,**FLAGS)
        atomic_json(output/'summary.json',summary)
        atomic_json(output/'progress.json',dict(status='completed',completed=4,total=4,**FLAGS))
        return summary
    except BaseException as error:
        atomic_json(output/'progress.json',dict(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
            active_job=active,completed=len(results),total=4,error=f'{type(error).__name__}: {error}',updated_at_utc=_utc(),**FLAGS))
        raise
    finally:
        cooling.finish()
        if train is not None: train.close()
        if validation is not None: validation.close()
