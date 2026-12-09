"""Four ordered Zuna head-warmup predictor jobs; real TRAIN only, no generation or TEST.

check verifies metadata/hashes and estimates time without loading model weights,
constructing models, decoding EEG rows, or updating an optimizer.
"""
from pathlib import Path
from copy import deepcopy
import csv
import io
import math
import os
import shutil
import time

import numpy as np

from . import c_zuna_head_warmup_training as engine
from . import c_predictor_utility as legacy
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_generator_control import atomic_json, CoolingBudget
from .development_data import load_development_split
from .regression_metrics import regression_metrics

CONFIG = 'configs/c_zuna_head_warmup_v1.json'
OUTPUT = 'artifacts/c_zuna_head_warmup_v1'
REPORT = 'reports/zuna_head_warmup_setup_20261201'
PARENT = 'artifacts/c_full_augmentation_utility_v1'
PREDICTORS = ('pyramidal_cnn', 'sf_raw', 'tcnet_no_tcn', 'population_readout')
GENERATORS = ('zuna_targeted_additional_epoch002',)
CODE = (CONFIG, 'scripts/c_70_zuna_head_warmup.py',
        'src/eeg_gaze/c_zuna_head_warmup_training.py',
        'src/eeg_gaze/c_zuna_head_warmup.py')
FLAGS = dict(test_arrays_accessed=False, test_evaluated=False, generated_samples=0,
             calibration_performed=False, full_real_reference_retrained=False,
             duplicated_real_reference_retrained=False)


def expected_order():
    return [(g, p) for g in GENERATORS for p in PREDICTORS]


def validate_config(config):
    fixed = dict(schema_version=1, seed=11, predictors=list(PREDICTORS), new_jobs=4,
        real_count=13793, synthetic_count=0, validation_count=3009, learning_rate=1e-5,
        max_epochs=505, head_epochs=5, head_learning_rate=1e-4, full_max_epochs=500, patience=10, sf_minimum_epochs=30, optimizer_start='fresh',
        population_transform='preserve_source_synthetic_transform', output_root=OUTPUT,
        report_root=REPORT, work_seconds=3600, rest_seconds=600, test_evaluation=False)
    _require(all(type(config.get(k)) is type(v) and config[k] == v for k,v in fixed.items()),
             'Synthetic-to-real configuration differs')
    _require([(j['generator'],j['predictor']) for j in config['jobs']] == expected_order(),
             'Run exactly the four Zuna predictors in frozen order')
    for j in config['jobs']:
        g,p = j['generator'],j['predictor']
        folder = 'c_zuna_predictor_utility_v1'
        expected = f'artifacts/{folder}/runs/{p}/synthetic_{g}'
        _require(j['arm'] == g+'_head5_to_real' and j['source_arm'] == 'synthetic_'+g
                 and j['report_path'] == expected+'/report.json'
                 and j['checkpoint_path'] == expected+'/selected.pt',
                 'Only completed S100 sources may initialize this queue')
    _require(set(config['parents']) == {PARENT, 'artifacts/c_zuna_predictor_utility_v1',
                                        'artifacts/c_synthetic_to_real_v1',
                                        'artifacts/c_g8_head_warmup_v1'},
             'Source registry differs')


def estimate(reports):
    by = {}
    for p in PREDICTORS:
        direct = next(r for r in reports if r['predictor'] == p
            and r['binding']['settings'].get('finetune_stage') == 'synthetic_to_real')
        staged = next(r for r in reports if r['predictor'] == p
            and r['binding']['settings'].get('finetune_stage') == 'g8_head5_to_real')
        head_rows = [r for r in staged['history'] if r['phase'] == 'head_only']
        full_rows = [r for r in staged['history'] if r['phase'] == 'full_finetune']
        _require(len(head_rows) == 5 and full_rows, 'Completed G8 phase timings missing')
        direct_seconds = float(np.median([r['epoch_seconds'] for r in direct['history']]))
        staged_seconds = float(np.median([r['epoch_seconds'] for r in full_rows]))
        head_seconds = float(np.median([r['epoch_seconds'] for r in head_rows]))
        by[p] = dict(previous_zuna_full_epochs=direct['epoch'],
            previous_g8_full_epochs=len(full_rows),
            zuna_direct_epoch_seconds=direct_seconds, g8_full_epoch_seconds=staged_seconds,
            full_epoch_seconds_low=min(direct_seconds, staged_seconds),
            full_epoch_seconds_high=max(direct_seconds, staged_seconds),
            head_epoch_seconds=head_seconds, head_timing_source='completed_G8_head5_same_predictor')
    def scenario(counts):
        result = dict(full_epochs_by_predictor=counts)
        for label in ('low','high'):
            per_model = {p: 1.2*(v['full_epoch_seconds_'+label]*counts[p] +
                5*v['head_epoch_seconds'])/60 for p,v in by.items()}
            active = sum(per_model.values())*60
            rest = max(0, math.floor((active-1e-9)/3600))*600
            result[label+'_active_minutes_by_predictor'] = per_model
            result[label+'_wall_hours'] = (active+rest)/3600
        return result
    return dict(by_predictor=by, overhead_multiplier=1.2,
        previous_zuna_stop_counts_scenario=scenario({p:v['previous_zuna_full_epochs'] for p,v in by.items()}),
        previous_g8_stop_counts_scenario=scenario({p:v['previous_g8_full_epochs'] for p,v in by.items()}),
        scenarios={str(n):scenario({p:n for p in PREDICTORS}) for n in (30,60,100,500)},
        caveat='Head timings measured in completed G8 head5 runs on the same predictors. '
        'Full-stage speed range uses Zuna direct and G8 staged median epochs; it is not a confidence interval. '
        'Includes 20% I/O/setup allowance and 10-minute hourly rests. Zuna staged stopping epochs '
        'have not been measured; paging and other workloads can change the elapsed time.')


def preflight(root):
    root = Path(root).resolve()
    config = _read(root/CONFIG)
    validate_config(config)
    consumed = {}
    def bind(relative, digest=None):
        path = legacy._path(root,relative)
        before = path.stat()
        value = _sha(path)
        after = path.stat()
        _require((before.st_size,before.st_mtime_ns) == (after.st_size,after.st_mtime_ns),
                 'Input changed while hashing: '+relative)
        _require(digest is None or value == digest, 'Frozen input changed: '+relative)
        consumed[relative] = value
        return value
    for folder, records in config['parents'].items():
        _require(set(records) == {'manifest.json','summary.json'}, 'Parent metadata registry differs')
        for name,digest in records.items(): bind(folder+'/'+name,digest)
        manifest, summary = _read(root/folder/'manifest.json'), _read(root/folder/'summary.json')
        _require(manifest['signature'] == summary['signature'] == _signature(manifest['contract'])
                 and summary['status'] == 'completed', 'Unfinished or changed parent experiment')
    previous = _read(root/PARENT/'manifest.json')['contract']
    parent_summary = _read(root/PARENT/'summary.json')
    # Reuse pinned code/assets/split metadata without reading synthetic EEG banks.
    for path,digest in previous['consumed_sha256'].items():
        if path.startswith(('src/','scripts/','configs/','assets/','provenance/','requirements',
                            'artifacts/a0_20261022/')):
            bind(path,digest)
    direct = _read(root/'artifacts/c_synthetic_to_real_v1/manifest.json')['contract']
    for path,digest in direct['consumed_sha256'].items():
        if path.startswith(('src/','scripts/','configs/')):
            bind(path,digest)
    for path in CODE: bind(path)
    settings = {p:engine.settings_for(p,root) for p in PREDICTORS}
    runtime = {p:engine.runtime(settings[p]) for p in PREDICTORS}
    _require(runtime == previous['runtime'], 'Historical runtime changed')
    reports, source_rows = [], []
    first_predictions = None
    for job in config['jobs']:
        bind(job['report_path'],job['report_sha256'])
        bind(job['checkpoint_path'],job['checkpoint_sha256'])
        report = _read(root/job['report_path'])
        engine.validate_source(report,job,settings[job['predictor']])
        _require(report['binding']['caller']['validation_binding'] == previous['validation_binding']
                 and report['binding']['caller']['source_archive_sha256'] == previous['source_archive_sha256'],
                 'Source data/validation contract changed')
        directory = Path(job['report_path']).parent
        for name,digest in report['artifact_sha256'].items():
            _require(Path(name).name == name, 'Unsafe source artifact name')
            rel = (directory/name).as_posix()
            if rel not in consumed: bind(rel,digest)
        if job['predictor'] == 'population_readout':
            _require(_read(root/directory/'transform.json') == engine.source_transform(report,job['predictor']),
                     'Source population transform file changed')
        with np.load(root/directory/'validation_predictions.npz',allow_pickle=False) as z:
            values = {k:z[k].copy() for k in ('targets_xy','subject_ids','source_indices')}
            if first_predictions is None: first_predictions = values
            _require(all(np.array_equal(values[k],first_predictions[k]) for k in values),
                     'Source checkpoints use different validation rows')
            metrics = regression_metrics(z['predicted_xy'],z['targets_xy'],pixels_per_mm=2.,
                                         subject_ids=z['subject_ids'].tolist())
            legacy._same_metrics(metrics,report['metrics'])
        reports.append(report)
        source_rows.append(dict(predictor=job['predictor'],generator=job['generator'],
            arm=job['source_arm'],stage='synthetic_only_source',metrics=report['metrics'],
            source_selected_epoch=job['selected_epoch']))
    # Bind comparison references and timing; no retraining or checkpoint restoration.
    references = []
    for p,b in previous['baselines'].items():
        bind(b['prediction_path'],previous['consumed_sha256'][b['prediction_path']])
        bind(b['record_path'],previous['consumed_sha256'][b['record_path']])
        references.append(dict(predictor=p, generator=None, arm='real_only_reused',
                               stage='historical_reference',metrics=b['metrics']))
    wanted = [r for r in previous['references'] if r['arm'] == 'real_duplicate']
    wanted += [r for r in parent_summary['results']
               if r['arm'] == 'real_plus_'+GENERATORS[0]]
    completed_direct = _read(root/'artifacts/c_synthetic_to_real_v1/summary.json')
    for row in completed_direct['results']:
        if row['generator'] != GENERATORS[0]:
            continue
        parent = Path('artifacts/c_synthetic_to_real_v1')
        rel = Path(row['report_path']).relative_to(parent).as_posix()
        report = _read(root/row['report_path'])
        wanted.append({**row, 'training_report_sha256':completed_direct['artifact_sha256'][rel],
                       'prediction_sha256':report['artifact_sha256']['validation_predictions.npz']})
    # The completed G8 head5 experiment supplies measured head timings and a reference.
    g8_summary = _read(root/'artifacts/c_g8_head_warmup_v1/summary.json')
    for row in g8_summary['results']:
        parent = Path('artifacts/c_g8_head_warmup_v1')
        rel = Path(row['report_path']).relative_to(parent).as_posix()
        report = _read(root/row['report_path'])
        wanted.append({**row, 'training_report_sha256':g8_summary['artifact_sha256'][rel],
                       'prediction_sha256':report['artifact_sha256']['validation_predictions.npz']})
    for row in wanted:
        bind(row['report_path'],row['training_report_sha256'])
        report = _read(root/row['report_path'])
        pred = (Path(row['report_path']).parent/'validation_predictions.npz').as_posix()
        bind(pred,row['prediction_sha256'])
        reports.append(report)
        references.append(dict(predictor=row['predictor'],generator=row.get('generator'),
            arm=row['arm'],stage='historical_reference',metrics=row['metrics']))
    _require(len(references) == 20, 'Expected R100, 2R, Zuna mixed/direct and G8 head5 per predictor')
    train = validation = None
    try:
        data = previous['data']
        train = load_development_split(data['archive_path'],root/data['split_dir'],'train')
        validation = load_development_split(data['archive_path'],root/data['split_dir'],'validation')
        _require(len(train)==13793 and len(validation)==3009
                 and sorted(set(train.subject_ids)) == data['train_subjects']
                 and sorted(set(validation.subject_ids)) == data['validation_subjects']
                 and not set(train.subject_ids)&set(validation.subject_ids),
                 'Real TRAIN/VALIDATION geometry differs')
        _require(train.indices.tolist() == previous['selection']['real_source_indices']
                 and np.array_equal(validation.indices,first_predictions['source_indices'])
                 and list(validation.subject_ids) == first_predictions['subject_ids'].tolist(),
                 'Real row ordering changed')
        selection = dict(mode='real_train_only',train_source_indices=train.indices.tolist(),
                         validation_source_indices=validation.indices.tolist(),
                         train_count=13793,synthetic_count=0,validation_count=3009)
    finally:
        if train is not None: train.close()
        if validation is not None: validation.close()
    return dict(config=config,jobs=config['jobs'],settings=settings,runtime=runtime,data=previous['data'],
        selection=selection,validation_binding=previous['validation_binding'],
        source_archive_sha256=previous['source_archive_sha256'],storage=previous['storage'],
        references=references,source_rows=source_rows,estimate=estimate(reports),
        consumed_sha256=consumed,
        code_sha256={p:d for p,d in consumed.items() if p.startswith(('src/','scripts/','configs/'))})


def disk_requirement(root,contract):
    retained = peak = 0
    pending = []
    for job in contract['jobs']:
        d = Path(root)/OUTPUT/'runs'/job['predictor']/job['arm']
        if not (d/'report.json').exists(): pending.append((job,d))
    for job,_ in pending:
        item = contract['storage'][job['predictor']]
        peak = max(peak, retained + max(2*item['resume_bytes'],
                                       item['resume_bytes']+item['selected_bytes']))
        retained += item['selected_bytes']+2*1024**2
    peak = max(peak,retained)
    existing = 0
    if pending:
        d = pending[0][1]
        existing = sum((d/n).stat().st_size for n in ('last.pt','last.pt.tmp','selected.pt')
                       if (d/n).is_file())
    required = max(0,peak-existing) + (256*1024**2 if pending else 0)
    free = shutil.disk_usage(root).free
    return dict(required_free_bytes=required,free_bytes=free,sufficient=free>=required,
                remaining_jobs=len(pending),policy='Atomic checkpoint/output peak plus 256 MiB; no paging reserve.')


def readiness(root):
    root = Path(root).resolve()
    contract = preflight(root)
    manifest = root/OUTPUT/'manifest.json'
    if manifest.exists():
        _require(_read(manifest) == dict(signature=_signature(contract),contract=contract),
                 'Existing fine-tuning contract differs')
    disk = disk_requirement(root,contract)
    result = dict(status='ready' if disk['sufficient'] else 'insufficient_disk',
        jobs=[{k:j[k] for k in ('predictor','generator','arm','selected_epoch')} for j in contract['jobs']],
        new_jobs=4,train_samples_per_epoch=13793,synthetic_samples_in_second_stage=0,
        validation_samples=3009,validation_role='real_outer_validation',
        learning_rate=1e-5,head_learning_rate=1e-4,head_epochs=5,max_epochs=505,full_max_epochs=500,patience=10,sf_minimum_epochs=30,
        population_transform='source RMS and anchors preserved',disk=disk,estimate=contract['estimate'],
        output=str(root/OUTPUT),models_constructed=0,weights_loaded=0,real_eeg_rows_read=0,
        optimizer_updates=0,**FLAGS)
    (root/REPORT).mkdir(parents=True,exist_ok=True)
    atomic_json(root/REPORT/'readiness.json',result)
    return result


def comparison(output,contract,results):
    baseline = {r['predictor']:r['metrics']['coordinate_rmse_mm']
                for r in contract['references'] if r['arm']=='real_only_reused'}
    duplicate = {r['predictor']:r['metrics']['coordinate_rmse_mm']
                for r in contract['references'] if r['arm']=='real_duplicate'}
    rows = []
    for r in [*contract['references'],*contract['source_rows'],*results]:
        m,p = r['metrics'],r['predictor']
        rows.append(dict(predictor=p,generator=r.get('generator'),arm=r['arm'],stage=r['stage'],
            selected_epoch=r.get('selected_epoch',r.get('source_selected_epoch')),
            coordinate_rmse_mm=m['coordinate_rmse_mm'],mean_euclidean_mm=m['mean_euclidean_mm'],
            delta_vs_real_only_mm=m['coordinate_rmse_mm']-baseline[p],
            delta_vs_real_duplicate_mm=m['coordinate_rmse_mm']-duplicate[p]))
    atomic_json(output/'comparison.json',dict(rows=rows,evaluation_set='real_outer_validation',
        samples=3009,seed=11,metric='coordinate_rmse_mm',
        caveat='Historical real baselines are reused; no equal-budget real-to-real continuation control.',**FLAGS))
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    legacy._atomic_text(output/'comparison.csv',stream.getvalue())


def verify_summary(output,summary,signature):
    _require(summary['status']=='completed' and summary['signature']==signature
             and summary['new_training_jobs_completed']==4
             and [(r['generator'],r['predictor']) for r in summary['results']]==expected_order(),
             'Fine-tuning completion registry differs')
    for path,digest in summary['artifact_sha256'].items():
        _require(_sha(legacy._path(output,path))==digest,'Completed fine-tuning artifact changed')


def run(root):
    root=Path(root).resolve()
    with _queue_lock(root/OUTPUT):
        contract=preflight(root)
        return _run_locked(root,contract)


def _run_locked(root,contract):
    output=root/OUTPUT
    signature=_signature(contract)
    manifest=dict(signature=signature,contract=contract)
    if (output/'manifest.json').exists():
        _require(_read(output/'manifest.json')==manifest,'Fine-tuning contract changed')
    else:
        _require({p.name for p in output.iterdir()} <= {'queue.lock'}, 'Unbound fine-tuning output')
        atomic_json(output/'manifest.json',manifest)
    if (output/'summary.json').exists():
        summary=_read(output/'summary.json')
        verify_summary(output,summary,signature)
        print('All 4 head-warmup jobs complete; no training restarted.',flush=True)
        return summary
    for path,digest in contract['code_sha256'].items():
        target=output/'source_snapshot'/path
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=target.with_name(target.name+'.copying')
            shutil.copy2(root/path,temporary)
            _require(_sha(temporary)==digest,'Source changed during snapshot')
            os.replace(temporary,target)
        _require(_sha(target)==digest,'Frozen source snapshot changed')
    cooling=CoolingBudget(output/'cooling.json',3600,600)
    train=validation=None
    results=[]
    active=None
    began=time.monotonic()
    try:
        data=contract['data']
        train=load_development_split(data['archive_path'],root/data['split_dir'],'train')
        validation=load_development_split(data['archive_path'],root/data['split_dir'],'validation')
        for number,job in enumerate(contract['jobs'],1):
            active=job
            cooling.check()
            disk=disk_requirement(root,contract)
            _require(disk['sufficient'],f"Need {disk['required_free_bytes']/1024**3:.2f} GiB free for remaining atomic checkpoint peak")
            print(f"Fine-tuning {number}/4: {job['predictor']} / {job['arm']}; source selected epoch {job['selected_epoch']}; 13793 REAL rows; head5 lr=1e-4 then full lr=1e-5",flush=True)
            atomic_json(output/'progress.json',dict(status='running',active_job=job,completed=len(results),total=4,**FLAGS))
            binding=dict(signature=signature,predictor=job['predictor'],arm=job['arm'],seed=11,
                source=deepcopy(job),selection_sha256=_signature(contract['selection']),
                validation_binding=contract['validation_binding'],train_count=13793,synthetic_count=0,
                source_archive_sha256=contract['source_archive_sha256'])
            directory=output/'runs'/job['predictor']/job['arm']
            report=engine.run_job(predictor=job['predictor'],train_data=train,validation_data=validation,
                destination=directory,settings=contract['settings'][job['predictor']],binding=binding,
                source_checkpoint=root/job['checkpoint_path'],source_report=_read(root/job['report_path']),
                asset_dir=root/'assets/research_routes/vit_base_patch16_224',cooling=cooling)
            results.append(dict(predictor=job['predictor'],generator=job['generator'],arm=job['arm'],
                stage='zuna_head5_to_real',selected_epoch=report['selected_epoch'],epochs=report['epoch'],
                source_selected_epoch=job['selected_epoch'],metrics=report['metrics'],
                report_path=(directory/'report.json').relative_to(root).as_posix(),
                training_steps=report['training_steps']))
            comparison(output,contract,results)
        cooling.finish()
        for path,digest in contract['consumed_sha256'].items():
            _require(_sha(legacy._path(root,path))==digest,'Input changed during fine-tuning: '+path)
        artifacts={n:_sha(output/n) for n in ('comparison.json','comparison.csv')}
        for job in contract['jobs']:
            d=output/'runs'/job['predictor']/job['arm']
            report=_read(d/'report.json')
            for name,digest in report['artifact_sha256'].items():
                artifacts[(d/name).relative_to(output).as_posix()]=digest
            for name in ('report.json','job.json'):
                artifacts[(d/name).relative_to(output).as_posix()]=_sha(d/name)
        summary=dict(status='completed',signature=signature,new_training_jobs_completed=4,
            results=results,completed_at_utc=_utc(),current_invocation_seconds=time.monotonic()-began,
            epoch_active_seconds=sum(_read(root/r['report_path'])['epoch_active_seconds'] for r in results),
            artifact_sha256=artifacts,validation_role='real_outer_validation',
            validation_samples=3009,cooling=cooling.snapshot(),**FLAGS)
        atomic_json(output/'summary.json',summary)
        atomic_json(output/'progress.json',dict(status='completed',completed=4,total=4,**FLAGS))
        return summary
    except BaseException as error:
        atomic_json(output/'progress.json',dict(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
            error=f'{type(error).__name__}: {error}',active_job=active,completed=len(results),total=4,**FLAGS))
        raise
    finally:
        cooling.finish()
        if train is not None: train.close()
        if validation is not None: validation.close()
