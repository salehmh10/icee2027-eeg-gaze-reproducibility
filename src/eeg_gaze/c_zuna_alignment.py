"""Bounded ZUNA alignment experiment; existing training/sampling stays frozen."""
from __future__ import annotations

from pathlib import Path
import shutil
import signal

import numpy as np
import torch

from .c_generator_control import atomic_json, CoolingBudget
from .c_generator_training import _read, _sha, _signature, _require, _utc, _queue_lock
from .c_zuna_sampling import preflight as base_preflight, load_model

CONFIG = 'configs/c_zuna_alignment_v1.json'
BASE_BANK = 'artifacts/c_zuna_sampling_v1/validation/epoch_017_euler_100/bank'
CODE = (CONFIG, 'scripts/c_60_finetune_zuna_alignment.py',
        'src/eeg_gaze/c_zuna_alignment.py', 'src/eeg_gaze/c_zuna_alignment_loss.py',
        'src/eeg_gaze/c_zuna_alignment_reference.py', 'src/eeg_gaze/c_zuna_alignment_training.py',
        'src/eeg_gaze/c_zuna_alignment_validation.py', 'src/eeg_gaze/c_generator_g5_validation.py',
        'src/eeg_gaze/c_g8_sampler_diagnostics.py')


def read_config(root):
    c = _read(root / CONFIG)
    fixed = dict(schema_version=1, max_epochs=3, draws_per_epoch=9656, batch_size=4,
                 auxiliary_generated=4, auxiliary_reference=16, auxiliary_every=16,
                 work_seconds=3600, rest_seconds=600, evaluation_steps=100,
                 evaluation_initial_seed=20261124, monitor_per_subject=5,
                 sampler_probe_subjects=20, test_accessed=False, predictor_training=False)
    _require(all(type(c.get(k)) is type(v) and c[k] == v for k,v in fixed.items()), 'Alignment experiment protocol differs')
    _require(c['sampler_step_candidates'] == [16,32], 'Surrogate candidates must be 16 then 32')
    for key in ('seed','warmup_optimizer_steps','calibration_batches','bandwidth_pairs','auxiliary_ramp_epochs'):
        _require(type(c[key]) is int and c[key] > 0, f'Invalid {key}')
    for key in ('adapter_learning_rate','pretrained_modulation_learning_rate','gradient_clip_norm',
                'spatial_gradient_fraction','subject_gradient_fraction','maximum_calibrated_weight',
                'surrogate_max_mean_feature_rms','surrogate_max_subject_feature_rms',
                'feature_scale_floor_fraction','log_floor_fraction','checkpoint_active_seconds','log_active_seconds'):
        _require(np.isfinite(c[key]) and c[key] > 0, f'Invalid {key}')
    _require(np.isfinite(c['weight_decay']) and c['weight_decay'] >= 0, 'Invalid weight decay')
    for key, parent in (('output','artifacts'),('report','reports')):
        relative = Path(c[key])
        destination = (root / relative).resolve()
        _require(not relative.is_absolute() and destination.is_relative_to(root / parent)
                 and destination.name.startswith('c_zuna_alignment_' if key == 'output' else 'zuna_alignment_'),
                 'Use a separate alignment output/report version inside the project')
    _require(c['minimum_free_gib'] >= 4 and all(np.isfinite(v) and v >= 0 for v in c['guards'].values()),
             'Invalid storage/guard settings')
    return c


def preflight(root):
    root = Path(root).resolve()
    c = read_config(root)
    base, train, audit = base_preflight(root)
    result = _read(root / BASE_BANK / 'result.json')
    _require(result['status'] == 'completed' and result['samples'] == 500
             and result['identity'] == dict(signature=_signature(base),epoch=17), 'Baseline ZUNA panel differs')
    _require(_sha(root / BASE_BANK / 'eeg.npy') == result['eeg_sha256'], 'Baseline bank checksum differs')
    contract = dict(config=c, base=base, baseline_bank=BASE_BANK,
                    baseline_bank_sha256=result['eeg_sha256'],
                    code_sha256={p:_sha(root/p) for p in CODE},
                    scope=dict(train=9656,validation=2051,test_accessed=False,predictor_training=False),
                    selection='Guarded minimum mean normalized channel/subject error on fixed 100-row development panel; no automatic production winner')
    _require(shutil.disk_usage(root).free >= c['minimum_free_gib'] * 1024**3,
             f'At least {c["minimum_free_gib"]} GiB free space required')
    return contract, train


def initialize(root, contract):
    output = root / contract['config']['output']
    manifest = output / 'manifest.json'
    signature = _signature(contract)
    if manifest.exists():
        old = _read(manifest)
        _require(old['signature'] == signature and old['contract'] == contract,
                 'Run is bound to different code/config/data; preserve it and use a new version')
        for p,digest in contract['code_sha256'].items():
            _require(_sha(output / 'source_snapshot' / p) == digest, 'Alignment source snapshot changed')
    else:
        _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Unbound output directory is not empty')
        for relative in CODE:
            target = output / 'source_snapshot' / relative
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(root/relative,target)
        atomic_json(manifest,dict(signature=signature,contract=contract,created_at_utc=_utc()))
    return output


def verify_contract_files(root, contract):
    expected = {**contract['base']['consumed_sha256'], **contract['base']['code_sha256'], **contract['code_sha256']}
    for relative,digest in expected.items():
        _require(_sha(root/relative) == digest,f'Bound input changed: {relative}')


def check(root):
    """CPU checkpoint strict load only; zero forward calls and zero generation."""
    root = Path(root).resolve()
    contract, train = preflight(root)
    torch.set_num_threads(train['cpu_threads'])
    model = load_model(root,contract['base'],train,torch.device('cpu'))
    report = dict(status='code_and_inputs_verified',signature=_signature(contract),
                  parameters=model.parameter_summary(),checkpoint_epoch=17,checkpoint_strictly_loaded=True,
                  forward_calls=0,optimizer_updates=0,generated_samples=0,test_accessed=False,
                  gpu_readiness='Not run by check; explicit run/readiness required for full-trajectory memory/gradient probe',
                  output=str(root/contract['config']['output']),planning_wall_hours=[8,14],
                  timing_is_unbenchmarked=True,created_at_utc=_utc())
    del model
    atomic_json(root/contract['config']['report']/'check.json',report)
    return report


def run(root, command, arm='both'):
    from .c_zuna_alignment_reference import prepare_reference
    from .c_zuna_alignment_training import readiness, train_arm
    from .c_zuna_alignment_validation import final_evaluation
    _require(command in ('prepare','readiness','train','evaluate','run'), 'Unknown command')
    _require(arm in ('both','control','targeted'), 'Unknown arm')
    root = Path(root).resolve()
    contract, train = preflight(root)
    c = contract['config']
    cancelled = [False]
    old_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT,lambda *_:cancelled.__setitem__(0,True))
    try:
        with _queue_lock(root/'artifacts/c_zuna_gpu_lock'), _queue_lock(root/c['output']):
            output = initialize(root,contract)
            cooling = CoolingBudget(output/'cooling.json',3600,600,cancelled=lambda:cancelled[0])
            try:
                reference = prepare_reference(root,contract,train,output,cooling)
                if command == 'prepare':
                    return reference
                if command == 'evaluate':
                    return final_evaluation(root,contract,train,output,cooling,arm)
                ready = readiness(root,contract,train,output,cooling,reference)
                if command == 'readiness':
                    return ready
                arms = ('control','targeted') if arm == 'both' else (arm,)
                results = {}
                for name in arms:
                    cooling.check()
                    results[name] = train_arm(root,contract,train,output,cooling,ready,name)
                if command == 'run':
                    results['evaluation'] = final_evaluation(root,contract,train,output,cooling,arm)
                verify_contract_files(root,contract)
                return dict(status='completed',output=str(output),results=results,test_accessed=False)
            except KeyboardInterrupt:
                return dict(status='paused',output=str(output),resume='Run exactly the same command; optimizer-boundary and bank-chunk checkpoints are retained.')
            finally:
                cooling.finish()
                torch.cuda.empty_cache()
    finally:
        signal.signal(signal.SIGINT,old_handler)
