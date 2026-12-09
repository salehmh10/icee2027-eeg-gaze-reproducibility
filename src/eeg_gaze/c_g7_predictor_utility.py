"""Sixteen G7 predictor runs under the completed G6 data/training protocol.

Read-only preflight verifies the selected G7 bank, exact historical subsets,
real validation and reused predictions. No generator, predictor or pilot is
constructed until an explicit manual training launch reaches run_job.
"""
from pathlib import Path
import shutil
import time
import numpy as np

from . import c_predictor_utility as legacy
from . import c_population_utility as population
from . import c_g5_predictor_utility as previous
from .c_g6_predictor_utility import write_comparison
from .c_g7_utility_data import PREDICTORS, GENERATOR, COUNT, G7Dataset, arm_specs, jobs_in_order
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_generator_g7_sampling import _load_conditions, verify_validation_match
from .c_synthetic_banks import _array_sha
from .c_ratio_data import load_real_metadata, validate_selections
from .development_data import load_development_split
from .research_final_metrics import score_final_prediction

CONFIG = 'configs/c_g7_predictor_utility_v1.json'
OUTPUT = 'artifacts/c_g7_predictor_utility_v1'
BANK_ROOT = 'artifacts/c_generator_g7_sampling_v1/production/best_denoising'
PARENT = 'artifacts/c_g6_predictor_utility_v1'
CANDIDATE = 'g7_epoch_099_ddim_250'
CODE = (CONFIG, 'scripts/c_32_train_g7_predictors.py',
        'scripts/c_14_train_ratios_compatible.py',
        'src/eeg_gaze/c_g7_predictor_utility.py', 'src/eeg_gaze/c_g7_utility_data.py',
        'src/eeg_gaze/c_g7_utility_training.py', 'src/eeg_gaze/c_g6_predictor_utility.py',
        'src/eeg_gaze/c_generator_g7_sampling.py')
FLAGS = dict(test_arrays_accessed=False, test_evaluated=False, calibration_performed=False,
             generated_samples=0, full_real_reference_retrained=False, matched_real_controls_retrained=False)


def verify_bank_contract(manifest, summary, selection, validation_manifest, validation_summary,
                         sample_manifest, provenance):
    """Reject a substituted bank/checkpoint or selection before reading EEG."""
    contract, signature = manifest['contract'], manifest['signature']
    _require(_signature(contract) == signature == summary['signature']
             and summary['status'] == 'completed' and summary['mode'] == 'production'
             and summary['candidate'] == contract['candidate'] == CANDIDATE
             and summary['epoch'] == contract['epoch'] == 99
             and contract['mode'] == 'production' and contract['count'] == COUNT,
             'Selected G7 bank is incomplete or belongs to another checkpoint')
    _require(_signature(validation_manifest['contract']) == validation_manifest['signature']
             == validation_summary['signature'] == selection['signature']
             and validation_summary['status'] == 'completed' and selection['status'] == 'selected'
             and validation_summary['synthetic_sample_count'] == 1500
             and len(validation_summary['candidates']) == 3
             and len({c['epoch'] for c in validation_summary['candidates']}) == 3
             and validation_summary['selected_epoch'] == selection['epoch'] == 99
             and validation_summary['selected_checkpoint'] == selection['checkpoint'] == 'best_denoising.pt',
             'Three-checkpoint G7 selection is inconsistent')
    _require(provenance['selection'] == selection, 'Production selection provenance differs')
    _require(_signature(sample_manifest['contract']) == sample_manifest['signature'],
             'Selected 500-case manifest changed')
    verify_validation_match(contract, sample_manifest['contract'])
    _require(contract['sampling_steps'] == 250 and contract['precision'] == 'float32'
             and contract['clipping'] is False, 'Selected G7 sampling protocol differs')
    return contract, signature


def _references(root, parent, completed, bind, baselines, validation_binding):
    """Verify old scores/row alignment, without old EEG banks or selected weights."""
    references, timing, seen = [], [], set()
    for row in [*parent['references'], *completed['results']]:
        key = (row['predictor'], row['arm'])
        _require(key not in seen and row['predictor'] in PREDICTORS, 'Duplicate/unknown historical result')
        seen.add(key)
        path = row['report_path']
        expected = row.get('training_report_sha256', parent['consumed_sha256'].get(path))
        _require(isinstance(expected, str), 'Historical report has no frozen checksum')
        bind(path, expected)
        report = _read(root / path)
        _require(report['status'] == 'completed'
                 and report['binding']['caller']['validation_binding'] == validation_binding
                 and report['binding']['caller']['predictor'] == row['predictor']
                 and report['binding']['caller']['arm'] == row['arm'], 'Historical result identity differs')
        prediction_path = (Path(path).parent / 'validation_predictions.npz').as_posix()
        bind(prediction_path, row['prediction_sha256'])
        _require(row['prediction_sha256'] == report['artifact_sha256']['validation_predictions.npz'],
                 'Historical prediction checksum differs')
        with np.load(root / prediction_path, allow_pickle=False) as arrays, np.load(
                root / baselines[row['predictor']]['prediction_path'], allow_pickle=False) as baseline:
            _require(all(np.array_equal(arrays[k], baseline[k]) for k in
                         ('targets_xy', 'subject_ids', 'source_indices')), 'Historical validation rows differ')
            metrics = score_final_prediction(arrays['predicted_xy'], arrays['targets_xy'],
                arrays['subject_ids'].tolist(), pixels_per_mm=2., geometry=parent['geometry'])
        legacy._same_metrics(metrics, row['metrics'])
        legacy._same_metrics(metrics, report['metrics'])
        family = previous._family(row['arm'])
        references.append(dict(row, status='reused', family=family, training_steps_this_run=0))
        timing.append(dict(predictor=row['predictor'], arm=row['arm'], family=family,
            epoch_seconds=report['epoch_active_seconds'], epochs=report['epoch'], report_path=path))
    return references, timing


def preflight(root, *, hourly_rest=False):
    root = Path(root).resolve()
    config = _read(root / CONFIG)
    _require(config['schema_version'] == 1 and config['predictors'] == list(PREDICTORS)
             and config['arms_in_order'] == [a['id'] for a in arm_specs()]
             and config['new_jobs'] == 16 and config['seed'] == 11 and config['bank_root'] == BANK_ROOT
             and config['bank_epoch'] == 99 and config['bank_candidate'] == CANDIDATE
             and config['samples_per_arm'] == COUNT and config['validation_samples'] == 3009
             and config['output_root'] == OUTPUT and config['reference_source']['root'] == PARENT
             and config['work_seconds'] == 3600 and config['rest_seconds'] == 600
             and config['test_evaluation'] is False and config['calibration'] is False,
             'Expected sixteen G7 jobs under the completed G6 protocol')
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
        bind(f'{PARENT}/{name}.json', config['reference_source'][name + '_sha256'])
    parent_manifest, parent_summary = [_read(root / PARENT / (n + '.json')) for n in ('manifest', 'summary')]
    old = parent_manifest['contract']
    _require(parent_summary['status'] == 'completed' and parent_summary['new_training_jobs_completed'] == 16
             and parent_summary['signature'] == parent_manifest['signature'] == _signature(old)
             and old['jobs'] == [dict(predictor=j['predictor'], arm=j['arm'].replace('g7_epoch099', 'g6_epoch030'))
                                 for j in jobs_in_order()], 'G6 reference is incomplete or its queue changed')
    # Preserve numerical code, initializers, split/normalization and real references.
    # Do not require previous generators' large EEG banks or selected predictor weights.
    for path, digest in old['consumed_sha256'].items():
        if path.startswith(('src/', 'scripts/', 'configs/', 'assets/', 'provenance/', 'requirements',
                            'artifacts/a0_20261022/', 'artifacts/c_generator_split_v1/',
                            'artifacts/c_generator_normalization_v1/')):
            bind(path, digest)
    for path in CODE:
        bind(path)
    for path, digest in config['bank_metadata_sha256'].items():
        bind(path, digest)
    validation_root = config['validation_root']
    sample_root = config['validation_sample_root']
    bank_manifest, bank_summary, provenance = [_read(root / BANK_ROOT / (n + '.json'))
                                              for n in ('manifest', 'summary', 'selection_provenance')]
    selection = _read(root / validation_root / 'selection.json')
    bc, bs = verify_bank_contract(bank_manifest, bank_summary, selection,
        _read(root / validation_root / 'manifest.json'), _read(root / validation_root / 'summary.json'),
        _read(root / sample_root / 'manifest.json'), provenance)
    _require(provenance['source'] == f'{validation_root}/selection.json'
             and provenance['source_sha256'] == consumed[provenance['source']], 'Selection provenance checksum differs')
    _require(bc['training_contract']['source_archive_sha256'] == old['source_archive_sha256'],
             'G7 source archive differs from G6')
    _require(bc['normalization_sha256'] == consumed['artifacts/c_generator_normalization_v1/normalization.json'],
             'Production normalization differs from G6')
    for name in ('conditions.json', 'conditions.npz', 'bank/result.json', 'bank/bank.json'):
        bind(f'{BANK_ROOT}/{name}', bank_summary['artifact_sha256'][name])
    labels_meta = _read(root / BANK_ROOT / 'conditions.json')
    _require(labels_meta['signature'] == bs and labels_meta['sha256'] == consumed[f'{BANK_ROOT}/conditions.npz'],
             'Production conditions changed')
    print('Checking completed G7 bank: 13793 windows, original units and chunk journal...', flush=True)
    integrity = inspect_bank(root / BANK_ROOT / 'bank', dict(signature=bs, candidate=CANDIDATE))
    consumed[f'{BANK_ROOT}/bank/eeg.npy'] = integrity['eeg_sha256']
    _require(bank_summary['artifact_sha256']['bank/eeg.npy'] == integrity['eeg_sha256']
             and bank_summary['bank'] == _read(root / BANK_ROOT / 'bank/result.json'),
             'Bank completion summaries disagree')
    for path, digest in bc['consumed_sha256'].items():
        if path.endswith(('conditions.npz', 'conditions.json')):
            bind(path, digest)
    source_conditions, _ = _load_conditions(root, bc)
    conditions = legacy._conditions(root / BANK_ROOT)
    _require(set(conditions) == set(source_conditions)
             and all(np.array_equal(conditions[k], source_conditions[k]) for k in conditions),
             'G7 bank conditions differ from the original TRAIN-only bank conditions')
    # Compare labels with G6's retained small condition metadata, never its EEG bank.
    previous_conditions = old['config']['bank_root'] + '/conditions.npz'
    bind(previous_conditions, old['consumed_sha256'][previous_conditions])
    with np.load(root / previous_conditions, allow_pickle=False) as g6_conditions:
        _require(set(g6_conditions.files) == set(conditions)
                 and all(np.array_equal(g6_conditions[k], conditions[k]) for k in conditions),
                 'G6 and G7 bank condition order/labels differ')
    train = validation = None
    data = old['data']
    try:
        print('Checking unchanged real TRAIN/VALIDATION and exact historical ratio rows...', flush=True)
        train = load_development_split(data['archive_path'], root / data['split_dir'], 'train')
        validation = load_development_split(data['archive_path'], root / data['split_dir'], 'validation')
        _require(len(train) == COUNT and len(validation) == 3009
                 and not set(train.subject_ids) & set(validation.subject_ids), 'Outer split changed')
        baselines, current_data = legacy._baseline_members(root, _read(root / legacy.CONFIG), bind, train, validation)
        more, population_data = population._baseline_members(root, _read(root / population.CONFIG), bind, train, validation)
        baselines.update(more)
        _require(current_data == population_data == data and baselines == old['baselines'],
                 'Historical real-only references changed')
        validation_binding = _signature(dict(indices=validation.indices.tolist(), subjects=list(validation.subject_ids)))
        _require(validation_binding == old['validation_binding'], 'Real validation alignment changed')
        metadata = load_real_metadata(root, train)
        validate_selections(metadata, conditions, old['selection'])
    finally:
        if train is not None:
            train.close()
        if validation is not None:
            validation.close()
    from .c_g7_utility_training import settings_for, runtime
    settings = {p: settings_for(p, root) for p in PREDICTORS}
    environment = {p: runtime(settings[p]) for p in PREDICTORS}
    _require(settings == old['settings'] and environment == old['runtime'],
             'Predictor settings/runtime differ from completed G6 experiments')
    references, timing = _references(root, old, parent_summary, bind, baselines, validation_binding)
    arms, jobs = arm_specs(), jobs_in_order()
    estimates = previous.estimate(jobs, arms, timing, hourly_rest=hourly_rest)
    estimates['caveat'] = 'G1-G6 same-predictor/family timings; G7 stopping and hardware speed may differ. Not an upper bound.'
    g6_timing = [t for t in timing if t['report_path'].startswith(PARENT + '/')]
    estimates['completed_g6_reference'] = dict(
        jobs=len(g6_timing), active_epoch_hours=sum(t['epoch_seconds'] for t in g6_timing) / 3600,
        work_hours=parent_summary['cooling']['total_work_seconds'] / 3600,
        rest_hours=parent_summary['cooling']['completed_rests'] * parent_summary['cooling']['rest_seconds'] / 3600,
        by_predictor=[dict(predictor=p, active_minutes=sum(t['epoch_seconds'] for t in g6_timing
            if t['predictor'] == p) / 60) for p in PREDICTORS])
    return dict(schema_version=1, config=config, banks=[dict(generator=GENERATOR, eeg_path=f'{BANK_ROOT}/bank/eeg.npy')],
        bank_signature=bs, integrity=integrity, baselines=baselines, references=references, data=data,
        source_archive_sha256=old['source_archive_sha256'], selection=old['selection'],
        selection_sha256=_signature(old['selection']), settings=settings, runtime=environment, geometry=old['geometry'],
        validation_binding=validation_binding, arms=arms, jobs=jobs, estimate=estimates, timing_sources=timing,
        consumed_sha256=consumed, code_sha256={p: d for p, d in consumed.items() if p.startswith(('src/', 'scripts/', 'configs/'))},
        cooling=dict(enabled=bool(hourly_rest), work_seconds=3600, rest_seconds=600), **FLAGS)


def inspect_bank(directory, expected_identity, *, scan=True):
    """Verify completion/hash and every committed chunk; no model or EEG transform."""
    directory = Path(directory)
    result, meta = _read(directory/'result.json'), _read(directory/'bank.json')
    _require(result['status'] == 'completed' and result['identity'] == meta['identity'] == expected_identity,
             'G7 bank is incomplete or has a different identity')
    _require(result['shape'] == meta['shape'] == [COUNT,128,500]
             and result['dtype'] == meta['dtype'] == 'float32'
             and result['units'] == meta['units'] == 'original_archive_eeg_units'
             and meta['axis_order'] == ['sample','channel','time'] and meta['batch_size'] == 4,
             'G7 bank shape, units or channel axes changed')
    _require(_sha(directory/'eeg.npy') == result['eeg_sha256'], 'Completed G7 signal checksum differs')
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



def disk_requirement(root,contract):
    sizes=dict(pyramidal_cnn=20*1024**2,sf_raw=12*1024**2,tcnet_no_tcn=560*1024**2,population_readout=4*1024**2)
    remaining=sum(sizes[j['predictor']] for j in contract['jobs']
                  if not (Path(root)/OUTPUT/'runs'/j['predictor']/j['arm']/'report.json').exists())
    free=shutil.disk_usage(root).free
    return dict(free_bytes=free,remaining_selected_weight_budget=remaining,reserve_bytes=6*1024**3,
                required_free_bytes=remaining+6*1024**3,sufficient=free>=remaining+6*1024**3)



def run(root,*,hourly_rest=False):
    root=Path(root).resolve();output=root/OUTPUT
    with _queue_lock(output):
        contract=preflight(root,hourly_rest=hourly_rest)
        signature=_signature(contract);total=len(contract['jobs'])
        path=output/'manifest.json'
        if path.exists():
            _require(_read(path)['contract']==contract and _read(path)['signature']==signature,'Existing G7 queue binding changed')
        else:
            _require(not any(p.name!='queue.lock' for p in output.iterdir()),'Unbound output exists')
            atomic_json(path,dict(signature=signature,contract=contract,created_at_utc=_utc()))
        if (output/'summary.json').exists():
            s=_read(output/'summary.json')
            _require(s['status']=='completed' and s['signature']==signature and s['new_training_jobs_completed']==total,'Invalid completion')
            for p,d in s['artifact_sha256'].items():
                _require(_sha(legacy._path(output,p))==d,'Completed artifact changed')
            print('All16 G7 predictor jobs already complete; no retraining.',flush=True)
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
            from .c_g7_utility_training import run_job
            for number,job in enumerate(contract['jobs'],1):
                active=job
                print(f'Job {number}/{total}: {job["predictor"]} / {job["arm"]}',flush=True)
                if cooling:cooling.check()
                atomic_json(output/'progress.json',dict(status='running',active_job=job,completed=len(results),total=total,updated_at_utc=_utc(),**FLAGS))
                view=G7Dataset(train,banks,conditions,job['arm'],contract['selection'],metadata)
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

