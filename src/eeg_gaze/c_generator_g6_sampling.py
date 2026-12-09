"""Explicit G6 checkpoint sampling: fixed validation panel or frozen TRAIN bank.

No automatic checkpoint winner or decoder training. Production requires the
caller to name one checkpoint after validation. Original units are restored
exactly once. The existing journaled bank writer resumes committed four-row
chunks and rejects corrupt/incompatible caches.
"""
from pathlib import Path
import re
import shutil
import time
import numpy as np

from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _queue_lock, _utc
from .c_generator_g6_training import OUTPUT as TRAINING, _prepare, _verify_bindings, _completed, _runtime_settings
from .c_synthetic_banks import write_bank, original_units, initial_noise, _array_sha

CODE = ('src/eeg_gaze/c_generator_g6_sampling.py', 'scripts/c_23_sample_g6.py',
        'src/eeg_gaze/c_synthetic_banks.py', 'src/eeg_gaze/c_synthetic_g5_banks.py')


def checkpoint_file(name):
    if not isinstance(name,str) or not re.fullmatch(r'(best_flow|terminal|milestone_epoch_\d{3})\.pt',name):
        raise ValueError('Name a G6 weights checkpoint: best_flow.pt, terminal.pt or milestone_epoch_NNN.pt')
    return name


def preflight(root, checkpoint, *, mode='validation', hourly_rest=False):
    root=Path(root).resolve()
    checkpoint=checkpoint_file(checkpoint)
    _require(mode in ('validation','production'), 'Unknown sampling role')
    _require((root/TRAINING/'summary.json').exists(), 'Complete G6 training before sampling checkpoints')
    config,binding=_prepare(root)
    trained=_read(root/TRAINING/'manifest.json')
    contract,signature=trained['contract'],trained['signature']
    _require(_signature(contract)==signature, 'Training manifest changed')
    _require({k:contract[k] for k in binding}==binding, 'Current code/data differs from trained G6')
    _verify_bindings(root,contract)
    for path,digest in contract['code_sha256'].items():
        _require(_sha(root/TRAINING/'source_snapshot'/path)==digest, 'Training snapshot changed')
    ref=_read(root/TRAINING/'feature_reference.json')
    _require(ref['signature']==signature and _sha(root/TRAINING/'feature_reference.npz')==ref['sha256'],
             'Feature reference changed')
    result=_completed(root/TRAINING/'g6',signature,ref['sha256'])
    summary=_read(root/TRAINING/'summary.json')
    _require(result is not None and summary['signature']==signature and summary['models']==[result]
             and summary['status']=='completed', 'Incomplete G6 training')
    _require(checkpoint in result['artifact_sha256'], 'Checkpoint was not retained by this G6 run')
    relative=f'{TRAINING}/g6/{checkpoint}'
    parent=('artifacts/c_generator_validation_v1' if mode=='validation'
            else 'artifacts/c_synthetic_banks_v1/n13793')
    stem='real_panel' if mode=='validation' else 'conditions'
    source=f'{parent}/{stem}.npz'
    source_meta=_read(root/parent/f'{stem}.json')
    source_manifest=_read(root/parent/'manifest.json')
    _require(_signature(source_manifest['contract'])==source_manifest['signature'] and
             source_meta['identity']==dict(signature=source_manifest['signature'],
                role='real_panel' if mode=='validation' else 'inner_train_conditions'), 'Condition identity changed')
    _require(_sha(root/source)==source_meta['sha256'], 'Frozen sampling conditions changed')
    origin=(source_manifest['contract'] if mode=='validation'
            else source_manifest['contract']['parent_contract'])
    _require(origin['normalization_sha256']==binding['normalization_sha256'] and
             origin['split_input_sha256']==binding['split_input_sha256'], 'Sampling split/normalization differs')
    # Bind the same normalization/partition indirectly through the original
    # training contract, then validate exact source indices before generation.
    consumed={relative:result['artifact_sha256'][checkpoint],source:source_meta['sha256'],
              f'{parent}/{stem}.json':_sha(root/parent/f'{stem}.json'),
              f'{parent}/manifest.json':_sha(root/parent/'manifest.json')}
    if mode=='validation':
        prior='artifacts/c_generator_g5_validation_v1/manifest.json'
        prior_manifest=_read(root/prior)
        _require(_signature(prior_manifest['contract'])==prior_manifest['signature'], 'G5 validation manifest changed')
        expected_noise=prior_manifest['contract']['initial_noise_sha256']
        _require(prior_manifest['contract']['training_contract']['normalization_sha256']==binding['normalization_sha256'],
                 'Historical validation normalization differs')
        consumed[prior]=_sha(root/prior)
    else:
        expected_noise=None
    return dict(schema_version=1,training_signature=signature,training_contract=contract,
        checkpoint=relative,checkpoint_sha256=consumed[relative],reference_sha256=ref['sha256'],
        source_conditions=source,consumed_sha256=consumed,mode=mode,count=500 if mode=='validation' else 13793,
        sampling_steps=100,batch_size=4,precision='float32',sampler='flow_explicit_euler',
        clipping=False,initial_seed=20261111 if mode=='validation' else 20261117,
        expected_noise_sha256=expected_noise,normalization_sha256=binding['normalization_sha256'],
        hourly_rest=bool(hourly_rest),code_sha256={p:_sha(root/p) for p in CODE},optimizer_updates=0)


def _load_conditions(root, contract):
    from .c_generator_data import load_generator_split, load_normalization
    from .c_generator_training_data import _load_role_metadata
    from .c_synthetic_g5_banks import validate_conditions
    spec=load_generator_split(root)
    normalization=load_normalization(root,root/'artifacts/c_generator_normalization_v1')
    with np.load(root/contract['source_conditions'],allow_pickle=False) as stored:
        data={k:stored[k].copy() for k in stored.files}
    if contract['mode']=='production':
        validate_conditions(data,spec,normalization,count=13793,seed=20261118)
        return data,normalization,None
    _require(data['eeg'].shape==(500,128,500) and data['xy'].shape==(500,2) and
             data['subject_index'].shape==data['source_index'].shape==(500,), 'Bad frozen validation panel')
    roles,_=_load_role_metadata(spec)
    valid=roles['validation']
    _require(len(np.unique(data['source_index']))==500 and
             np.isin(data['source_index'],valid.source_indices).all(), 'Panel is outside inner VALIDATION')
    identities={int(index):spec.subject_to_index[subject] for index,subject
                in zip(valid.source_indices,valid.subject_ids)}
    _require(np.array_equal(data['subject_index'],[identities[int(i)] for i in data['source_index']]),
             'Validation subject labels differ from frozen source rows')
    _require(np.isfinite(data['eeg']).all() and np.isfinite(data['xy']).all() and
             data['subject_index'].min()>=0 and data['subject_index'].max()<len(spec.subject_to_index), 'Invalid panel')
    conditions=dict(source_index=data['source_index'],subject_index=data['subject_index'],xy_normalized=data['xy'])
    return conditions,normalization,original_units(data['eeg'],normalization)


def run(root, checkpoint, *, mode='validation', hourly_rest=False):
    import torch
    from .c_generator_g6_training import _build, _atomic_npz
    from .c_generator_g5_model import flow_sample
    from .c_generator_quality import quality_metrics
    from .c_generator_pilot import _runtime_identity
    root=Path(root).resolve()
    contract=preflight(root,checkpoint,mode=mode,hourly_rest=hourly_rest)
    trained=contract['training_contract']
    _runtime_settings(trained['config'])
    _require(_runtime_identity('cuda')==trained['runtime'], 'Runtime differs from G6 training')
    saved=torch.load(root/contract['checkpoint'],map_location='cpu',weights_only=True)
    _require(saved['signature']==contract['training_signature'] and saved['variant']=='g6' and
             saved['reference_sha256']==contract['reference_sha256'] and saved['architecture']==trained['architecture']
             and saved['objective']=='conditional_linear_path_flow_matching', 'Checkpoint identity differs')
    epoch=saved['epoch']
    candidate=f'g6_epoch_{epoch:03d}_euler_100'
    # Same epoch/state requested through an alias must not collide silently.
    destination=root/f'artifacts/c_generator_g6_sampling_v1/{mode}/{candidate}/{Path(checkpoint).stem}'
    signature=_signature(contract)
    with _queue_lock(destination):
        manifest=destination/'manifest.json'
        if manifest.exists():
            _require(_read(manifest)==dict(signature=signature,contract=contract), 'Sampling contract changed')
        else:
            _require({p.name for p in destination.iterdir()}=={'queue.lock'}, 'Unbound sampling output')
            for path in CODE:
                target=destination/'source_snapshot'/path
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(root/path,target)
            atomic_json(manifest,dict(signature=signature,contract=contract))
        for path,digest in contract['code_sha256'].items():
            _require(_sha(destination/'source_snapshot'/path)==digest, 'Sampling source snapshot changed')
        conditions,normalization,real=_load_conditions(root,contract)
        labels=destination/'conditions.npz'
        label_meta=destination/'conditions.json'
        if label_meta.exists():
            _require(_sha(labels)==_read(label_meta)['sha256'] and _read(label_meta)['signature']==signature,
                     'Output conditions changed')
        else:
            _atomic_npz(labels,conditions)
            atomic_json(label_meta,dict(signature=signature,sha256=_sha(labels)))
        if mode=='validation':
            initial=torch.randn((500,128,500),generator=torch.Generator('cpu').manual_seed(20261111)).numpy()
            _require(_array_sha(initial)==contract['expected_noise_sha256'], 'Common validation noise differs')
        else:
            initial=None
        model=None
        cooling=CoolingBudget(destination/'cooling.json') if hourly_rest else None
        last_log=time.monotonic()

        def make_batch(start,end):
            nonlocal model
            if model is None:
                model,_=_build(root,trained['config'],trained,len(normalization['subject_to_index']),torch.device('cuda'))
                model.load_state_dict(saved['model'],strict=True)
                model.eval()
            noise=initial[start:end] if initial is not None else initial_noise(20261117,start,end)
            torch.cuda.synchronize(); tick=time.monotonic()
            generated=flow_sample(model,torch.from_numpy(noise).to('cuda'),
                torch.as_tensor(conditions['xy_normalized'][start:end],device='cuda',dtype=torch.float32),
                torch.as_tensor(conditions['subject_index'][start:end],device='cuda',dtype=torch.long),steps=100)
            torch.cuda.synchronize()
            return original_units(generated.cpu().numpy(),normalization),time.monotonic()-tick,_array_sha(noise)

        def progress(done,cached,fresh_rows,fresh_seconds):
            nonlocal last_log
            if done==contract['count'] or time.monotonic()-last_log>=30:
                remaining=(contract['count']-done)*fresh_seconds/fresh_rows if fresh_rows else None
                atomic_json(destination/'progress.json',dict(saved_samples=done,count=contract['count'],
                    estimated_remaining_compute_seconds=remaining,updated_at_utc=_utc()))
                print(f'{candidate}: {done}/{contract["count"]} samples saved.',flush=True)
                last_log=time.monotonic()
        try:
            bank=write_bank(destination/'bank',identity=dict(signature=signature,candidate=candidate),
                count=contract['count'],batch_size=4,make_batch=make_batch,progress=progress,
                before_batch=cooling.check if cooling else None)
            if cooling: cooling.finish()
            if mode=='validation':
                metric_path=destination/'quality.json'
                if metric_path.exists():
                    _require(_read(metric_path)['signature']==signature, 'Quality report identity differs')
                else:
                    generated=np.load(destination/'bank/eeg.npy',mmap_mode='r',allow_pickle=False)
                    try:
                        metrics=quality_metrics(real,generated,conditions['xy_normalized'],conditions['subject_index'])
                    finally:
                        generated._mmap.close()
                    atomic_json(metric_path,dict(signature=signature,epoch=epoch,metrics=metrics,
                        role='inner_validation_development',automatic_winner_selection=False,
                        predictor_consistency_evaluated=False))
            for path,digest in {**contract['consumed_sha256'],**contract['code_sha256']}.items():
                _require(_sha(root/path)==digest, f'Sampling input changed: {path}')
            report=dict(status='completed',signature=signature,candidate=candidate,bank=bank,
                mode=mode,epoch=epoch,optimizer_updates=0,output=str(destination))
            atomic_json(destination/'summary.json',report)
            print(f'G6 sampling completed: {destination}',flush=True)
            return report
        finally:
            if cooling: cooling.flush()
            del model
            torch.cuda.empty_cache()
