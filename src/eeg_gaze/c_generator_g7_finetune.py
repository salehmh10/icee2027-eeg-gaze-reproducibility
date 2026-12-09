"""Two matched G7 fine-tunes, fresh optimizers, fixed twenty-epoch budget.

No work happens on import. Frozen G7 code/data and the epoch99 weights remain
untouched. Resume preserves batch position, weights, optimizer, scaler and RNG.
The control and regularized arm start independently from the SAME checkpoint.
"""
from __future__ import annotations

import csv
import gc
import io
import math
from pathlib import Path
import random
import shutil
import signal
import statistics
import time

from . import c_generator_g7_training as parent
from .c_generator_control import CoolingBudget, atomic_json
from .c_generator_training import (_read, _require, _sha, _signature, _utc, _queue_lock,
    _atomic_torch_save, _cpu_weights, _rng_state, _restore_rng, _tensor_batch,
    _validation, _check_current_files)
from .c_generator_g7_finetune_loss import SignalPenalty, objective
from .c_generator_g7_finetune_quality import quality as _quality

CONFIG = 'configs/c_generator_g7_finetune_v1.json'
OUTPUT = 'artifacts/c_generator_g7_finetune_v1'
ARMS = ('control', 'spectral_spatial')
PARENT = 'artifacts/c_generator_g7_training_v1'
BASE_SHA = '0d29783d368a884e6a7a8d94e352ba76abbb554c14e8afdee8fc4f68aee9bc1b'
CODE = tuple(parent.CODE_FILES) + (CONFIG, 'scripts/c_33_finetune_g7.py',
    'src/eeg_gaze/c_generator_g7_finetune.py', 'src/eeg_gaze/c_generator_g7_finetune_loss.py',
    'src/eeg_gaze/c_generator_g7_finetune_quality.py')
LOSS_KEYS = ('velocity', 'psd', 'amplitude', 'correlation', 'auxiliary', 'total', 'gate_mean')
FLAGS = dict(inner_test_accessed=False, outer_validation_accessed=False,
             outer_test_accessed=False, predictors_trained=False,
             bulk_generation_performed=False, extra_pilot_optimizer_steps=0)


def _config(root):
    c = _read(root / CONFIG)
    _require(c['schema_version'] == 1 and c['arms_in_order'] == list(ARMS)
             and c['base_checkpoint'] == PARENT + '/g7/best_denoising.pt'
             and c['base_checkpoint_sha256'] == BASE_SHA and c['base_epoch'] == 99,
             'Expected two independent arms from G7 epoch99')
    expected = dict(seed=20261115, shuffle_seed=20261116, validation_seed=20261105,
        epochs_per_arm=20, early_stopping=False, batch_size=4, validation_batch_size=4,
        cpu_threads=4, precision='float16', learning_rate=.00002, weight_decay=.0001,
        gradient_clip_norm=1., amp_initial_scale=128., amp_growth_interval=1000000000,
        checkpoint_active_seconds=300, work_seconds=3600, rest_seconds=600)
    for key, value in expected.items():
        _require(type(c[key]) is type(value) and c[key] == value, f'Paired policy changed: {key}')
    d = c['regularization']
    for key, value in dict(psd_weight=.05, amplitude_weight=.05, correlation_weight=.1,
            ramp_epochs=5, minimum_alpha_bar=.25, sample_rate=500, welch_lengths=[250, 500],
            frequency_range_hz=[1.,45.], normalized_variance_floor=.000001).items():
        _require(_signature(d[key]) == _signature(value), f'Signal penalty changed: {key}')
    for key, value in dict(epochs=[5,10,20], panel_count=100, panel_seed=20261107,
                          sampling_seed=20261108, sampling_steps=250).items():
        _require(_signature(c['quality'][key]) == _signature(value), f'Quality policy changed: {key}')
    return c


def estimate(config, history, seconds_per_500):
    recent = history[-5:]
    epoch_seconds = statistics.median(x['training_active_seconds'] + x['validation_active_seconds'] for x in recent)
    control = config['epochs_per_arm'] * epoch_seconds
    panels = 1 + 2 * len(config['quality']['epochs'])
    quality = panels * config['quality']['panel_count'] * seconds_per_500 / 500
    active = [(control + control * factor + quality) * overhead
              for factor, overhead in ((1.08,1.05),(1.18,1.10),(1.35,1.20))]
    elapsed = [s + math.floor(s/config['work_seconds']) * config['rest_seconds'] for s in active]
    return dict(source_epochs=[x['epoch'] for x in recent], measured_base_epoch_seconds=epoch_seconds,
        control_compute_minutes=control/60, regularized_compute_minutes_range=[control*1.08/60, control*1.35/60],
        quality_panels=panels, quality_samples=panels*config['quality']['panel_count'],
        quality_compute_minutes=quality/60, active_hours=dict(zip(('low','central','high'),[s/3600 for s in active])),
        with_cooling_hours=dict(zip(('low','central','high'),[s/3600 for s in elapsed])),
        method='G7 last five measured train+validation epochs; penalty overhead assumed 8-35%, I/O 5-20%; no training benchmark.',
        caveat='Planning estimates, not bounds. Additional loss overhead is unmeasured; laptop speed may change.')


def _prepare(root):
    c = _config(root)
    _, architecture, old_binding = parent._prepare(root)
    manifest = _read(root / PARENT / 'manifest.json')
    old = manifest['contract']
    _require(_signature(old) == manifest['signature'], 'G7 manifest changed')
    _require(old['architectures'] == architecture['models']
             and old['normalization_sha256'] == old_binding['normalization_sha256']
             and old['source_archive_sha256'] == old_binding['source_archive_sha256'], 'G7 data/architecture differs')
    for path, digest in old['code_sha256'].items():
        _require(_sha(root/path) == digest, f'Frozen G7 source changed: {path}')
    result = _read(root/PARENT/'g7/result.json')
    _require(result['status'] == 'completed' and result['signature'] == manifest['signature']
             and result['best_denoising_epoch'] == 99
             and result['checkpoint_sha256']['best_denoising.pt'] == BASE_SHA,
             'Base G7 training or chosen checkpoint differs')
    bound = dict(old_binding['data_binding_sha256'])
    for relative in (PARENT+'/manifest.json', PARENT+'/g7/result.json', c['base_checkpoint'],
                     'artifacts/c_generator_g7_validation_v1/summary.json'):
        bound[relative] = _sha(root/relative)
    _require(bound[c['base_checkpoint']] == BASE_SHA, 'Base checkpoint checksum differs')
    validation = _read(root/'artifacts/c_generator_g7_validation_v1/summary.json')
    selected = next(x for x in validation['candidates'] if x['epoch'] == 99)
    _require(validation['status'] == 'completed' and selected['checkpoint_sha256'] == BASE_SHA
             and selected['steps'] == 250, 'Sampling timing reference differs')
    binding = dict(schema_version=1, config=c, architecture=architecture['models']['g7'],
        diffusion=architecture['diffusion'], parent_training_signature=manifest['signature'],
        base_checkpoint_sha256=BASE_SHA, base_validation_velocity_mse=result['best_validation_velocity_mse'],
        code_sha256={p:_sha(root/p) for p in CODE}, data_binding_sha256=bound,
        normalization_sha256=old_binding['normalization_sha256'],
        source_archive_sha256=old_binding['source_archive_sha256'],
        train_count=9656, validation_count=2051, updates_per_arm=c['epochs_per_arm']*math.ceil(9656/c['batch_size']),
        estimate=estimate(c, result['history'], selected['generation_seconds']), **FLAGS)
    return c, binding


def preflight(root):
    root = Path(root).resolve()
    c, binding = _prepare(root)
    free = shutil.disk_usage(root).free
    return dict(status='ready' if free >= 3*1024**3 else 'needs_disk_space',
        arms=c['arms_in_order'], base_epoch=99, additional_epochs_per_arm=20,
        optimizer_updates_per_arm=binding['updates_per_arm'], learning_rate=c['learning_rate'],
        train_count=9656, validation_count=2051, estimate=binding['estimate'],
        free_bytes=free, required_free_bytes=3*1024**3,
        output=str(root/OUTPUT), metadata_signature=_signature(binding),
        eeg_rows_read=0, models_constructed=0, training_steps=0, **FLAGS)


def _bind_manifest(root, output, contract):
    path = output/'manifest.json'
    signature = _signature(contract)
    if path.exists():
        m = _read(path)
        _require(m['signature'] == signature and m['contract'] == contract,
                 'Fine-tuning code/config/data/runtime changed; existing run cannot be overwritten')
        for p, digest in contract['code_sha256'].items():
            _require(_sha(output/'source_snapshot'/p) == digest, 'Frozen fine-tune snapshot changed')
    else:
        _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Unbound fine-tune output exists')
        for p in contract['code_sha256']:
            destination = output/'source_snapshot'/p
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/p, destination)
        atomic_json(path, dict(signature=signature, contract=contract, created_at_utc=_utc()))
    return signature


def _completed(directory, signature, arm, config, contract):
    path = directory/'result.json'
    if not path.exists():
        return None
    r = _read(path)
    _require(r['status'] == 'completed' and r['signature'] == signature and r['arm'] == arm
             and r['completed_epochs'] == config['epochs_per_arm']
             and r['optimizer_updates'] == contract['updates_per_arm']
             and r['base_checkpoint_sha256'] == contract['base_checkpoint_sha256'], 'Invalid completed fine-tune')
    for p, digest in r['artifact_sha256'].items():
        target = (directory/p).resolve()
        _require(target.is_relative_to(directory.resolve()) and _sha(target) == digest,
                 f'Completed fine-tune artifact changed: {p}')
    return r


def _load_base(model, root, config, contract):
    import torch
    _require(_sha(root/config['base_checkpoint']) == contract['base_checkpoint_sha256'], 'Base weights changed')
    base = torch.load(root/config['base_checkpoint'], map_location='cpu', weights_only=True)
    _require(base['epoch'] == 99 and base['signature'] == contract['parent_training_signature'],
             'Base checkpoint identity differs')
    model.load_state_dict(base['model'], strict=True)


def _check_resume(state, arm, signature, config, train_count):
    _require(state['signature'] == signature and state['arm'] == arm, 'Fine-tune resume identity differs')
    epoch, cursor = state['current_epoch'], state['cursor']
    _require(type(epoch) is int and 1 <= epoch <= config['epochs_per_arm']
             and type(cursor) is int and 0 <= cursor <= train_count
             and (cursor % config['batch_size'] == 0 or cursor == train_count), 'Invalid resume position')
    _require(state['phase'] in ('base_quality','training','validation','quality','finished'), 'Invalid resume phase')
    _require(state['optimizer_updates'] == (epoch-1)*math.ceil(train_count/config['batch_size'])
             + math.ceil(cursor/config['batch_size']) and state['train_samples'] == cursor,
             'Resume update/sample counters differ')
    completed = epoch if state['phase'] in ('quality','finished') else epoch-1
    _require([x['epoch'] for x in state['history']] == list(range(1,completed+1)), 'Resume history differs')
    if state['phase'] in ('validation','quality','finished'):
        _require(cursor == train_count, 'Resume epoch coverage incomplete')
    if state['phase'] == 'finished':
        _require(epoch == config['epochs_per_arm'], 'Fixed paired budget was not completed')


def _write_comparison(output):
    rows = []
    for arm, directory in [('base_epoch099',output/'base'), *[(a,output/a) for a in ARMS]]:
        history_path = directory/'history.json'
        history = {r['epoch']:r for r in _read(history_path)} if history_path.exists() else {}
        for path in sorted((directory/'quality').glob('epoch_*.json')):
            record = _read(path); m = record['metrics']; epoch = record['epoch']
            rows.append(dict(arm=arm,additional_epoch=epoch,
                validation_velocity_mse=history.get(epoch,{}).get('validation_velocity_mse'),
                psd_rmse_db=m['spectral']['mean_psd_log_rmse_db'],
                psd_shape_rmse_db=m['spectral']['normalized_psd_shape_log_rmse_db'],
                amplitude_error_percent=100*m['amplitude']['mean_absolute_relative_channel_std_error'],
                channel_correlation_mae=m['channel_correlation']['off_diagonal_mean_absolute_error'],
                subject_feature_rmse=m['subject_fingerprint']['macro_standardized_rmse'],
                gaze_feature_correlation_mae=m['gaze_association']['within_subject_feature_correlation_mae'],
                within_subject_variance_ratio=m['additional_diagnostics']['within_subject_log_band_variance_ratio'],
                mean_gaze_correlation_mae=m['additional_diagnostics']['mean_gaze_correlation_mae'],
                amplitude_gaze_correlation_mae=m['additional_diagnostics']['std_gaze_correlation_mae'],
                panel_count=m['panel_sample_count'],sampling_steps=m['sampling']['steps']))
    if rows:
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        path = output/'comparison.csv'; temporary = path.with_suffix('.csv.tmp')
        temporary.write_text(stream.getvalue(),encoding='utf-8',newline=''); temporary.replace(path)


def _train_one(root, output, arm, data, panel, config, signature, cooling, cancelled, contract):
    import numpy as np
    import torch
    from .c_generator_g7_model import build_g7
    from .c_generator_pilot import cosine_alpha_bar
    directory = output/arm
    previous = _completed(directory,signature,arm,config,contract)
    if previous is not None:
        print(f'{arm}: verified complete; no repeat training.',flush=True)
        return previous
    directory.mkdir(exist_ok=True)
    device = torch.device('cuda')
    random.seed(config['seed']); np.random.seed(config['seed'])
    torch.manual_seed(config['seed']); torch.cuda.manual_seed_all(config['seed'])
    model = build_g7(len(data.spec.subject_to_index),contract['architecture']).to(device)
    # ALWAYS initialize each branch from the original epoch99, never control weights.
    _load_base(model,root,config,contract)
    _require(all(p.requires_grad for p in model.parameters()), 'All model weights must remain trainable')
    penalty = SignalPenalty(data.normalization,config['regularization']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    scaler = torch.amp.GradScaler('cuda',init_scale=config['amp_initial_scale'],growth_interval=config['amp_growth_interval'])
    schedule = cosine_alpha_bar(device)
    # Both arms draw identical timesteps/noise after model construction/loading.
    torch.manual_seed(config['seed']+1); torch.cuda.manual_seed_all(config['seed']+1)
    latest = directory/'latest.pt'
    state = dict(signature=signature,arm=arm,current_epoch=1,cursor=0,phase='base_quality',
        train_samples=0,loss_sums={k:0. for k in LOSS_KEYS},epoch_active_seconds=0.,optimizer_updates=0,
        history=[],best_loss=contract['base_validation_velocity_mse'],best_epoch=0,best_weights=_cpu_weights(model))
    if latest.exists():
        saved = torch.load(latest,map_location='cpu',weights_only=False)
        state = saved['state']; _check_resume(state,arm,signature,config,len(data.train))
        model.load_state_dict(saved['model'],strict=True); optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler']); _restore_rng(saved['rng']); del saved
        print(f'Resumed {arm}: epoch {state["current_epoch"]}, row {state["cursor"]}, phase {state["phase"]}',flush=True)
    atomic_json(directory/'model_info.json',dict(arm=arm,base_epoch=99,base_checkpoint_sha256=contract['base_checkpoint_sha256'],
        parameters=sum(p.numel() for p in model.parameters()),all_weights_trainable=True,fresh_optimizer_per_arm=True))
    last_saved_work = cooling.snapshot()['total_work_seconds']; safe = True

    def save():
        nonlocal last_saved_work
        torch.cuda.synchronize()
        _check_resume(state,arm,signature,config,len(data.train))
        _atomic_torch_save(latest,dict(state=state,model=model.state_dict(),optimizer=optimizer.state_dict(),
                                     scaler=scaler.state_dict(),rng=_rng_state()))
        atomic_json(directory/'history.json',state['history'])
        atomic_json(output/'progress.json',dict(status='running',arm=arm,phase=state['phase'],
            current_epoch=state['current_epoch'],epochs_per_arm=config['epochs_per_arm'],next_training_row=state['cursor'],
            optimizer_updates=state['optimizer_updates'],updated_at_utc=_utc(),**FLAGS))
        last_saved_work = cooling.snapshot()['total_work_seconds']; cooling.flush()

    def boundary():
        if cancelled():
            raise KeyboardInterrupt
        cooling.check(before_rest=save)
        if cooling.snapshot()['total_work_seconds']-last_saved_work >= config['checkpoint_active_seconds']:
            save()

    try:
        if not latest.exists(): save()
        while state['phase'] != 'finished':
            epoch = state['current_epoch']
            if state['phase'] == 'base_quality':
                (output/'base').mkdir(exist_ok=True)
                _quality(model,0,panel,data,schedule,config,device,output/'base',signature,boundary)
                _write_comparison(output)
                state['phase'] = 'training'; save()
            if state['phase'] == 'training':
                model.train()
                order = np.random.default_rng(config['shuffle_seed']+epoch).permutation(len(data.train))
                while state['cursor'] < len(order):
                    boundary(); tick = time.perf_counter()
                    chosen = order[state['cursor']:state['cursor']+config['batch_size']]
                    clean,gaze,subjects = _tensor_batch(data.train,chosen,device)
                    safe = False; optimizer.zero_grad(set_to_none=True)
                    t = torch.randint(0,1000,(len(clean),),device=device); noise = torch.randn_like(clean)
                    alpha = schedule[t]; a = alpha.sqrt().view(-1,1,1); s = (1-alpha).sqrt().view(-1,1,1)
                    noisy = a*clean+s*noise
                    with torch.autocast(device_type='cuda',dtype=torch.float16):
                        prediction = model(noisy,t,gaze,subjects)
                    loss,parts = objective(prediction,noisy,clean,noise,alpha,arm=arm,epoch=epoch,penalty=penalty)
                    values = {k:float(v.item()) for k,v in parts.items()}
                    _require(all(math.isfinite(v) for v in values.values()),'Nonfinite fine-tune loss')
                    scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip_norm'],error_if_nonfinite=True)
                    old_scale = scaler.get_scale(); scaler.step(optimizer); scaler.update()
                    _require(scaler.get_scale() >= old_scale,'AMP skipped an update; no silent retry')
                    torch.cuda.synchronize()
                    state['cursor'] += len(clean); state['train_samples'] += len(clean); state['optimizer_updates'] += 1
                    for key in LOSS_KEYS: state['loss_sums'][key] += values[key]*len(clean)
                    state['epoch_active_seconds'] += time.perf_counter()-tick
                    safe = True
                    del loss,parts,prediction,noisy,clean,noise
                    if state['cursor'] % 1000 == 0:
                        print(f'{arm} epoch {epoch}/{config["epochs_per_arm"]}: {state["cursor"]}/{len(order)} rows',flush=True)
                    boundary()
                state['phase'] = 'validation'; save()
            if state['phase'] == 'validation':
                began = cooling.snapshot()['total_work_seconds']
                val = _validation(model,data.validation,schedule,config,device,boundary)
                seconds = cooling.snapshot()['total_work_seconds']-began
                if val < state['best_loss']:
                    state.update(best_loss=val,best_epoch=epoch,best_weights=_cpu_weights(model))
                state['history'].append(dict(epoch=epoch,
                    **{'training_'+k:state['loss_sums'][k]/state['train_samples'] for k in LOSS_KEYS},
                    validation_velocity_mse=val,training_active_seconds=state['epoch_active_seconds'],
                    validation_active_seconds=seconds,optimizer_updates=state['optimizer_updates'],
                    ramp_fraction=min(1.,epoch/config['regularization']['ramp_epochs']) if arm!='control' else 0.))
                state['phase'] = 'quality'; save()
                row = state['history'][-1]
                print(f'{arm} epoch {epoch}/{config["epochs_per_arm"]} | velocity={row["training_velocity"]:.6f} '
                      f'aux={row["training_auxiliary"]:.6f} val_velocity={val:.6f} | fixed matched budget',flush=True)
            if state['phase'] == 'quality':
                if epoch in config['quality']['epochs']:
                    snapshot = directory/f'milestone_epoch_{epoch:03d}.pt'
                    if not snapshot.exists():
                        _atomic_torch_save(snapshot,dict(signature=signature,arm=arm,epoch=epoch,base_epoch=99,
                            base_checkpoint_sha256=contract['base_checkpoint_sha256'],model=_cpu_weights(model)))
                    _quality(model,epoch,panel,data,schedule,config,device,directory,signature,boundary)
                    _write_comparison(output)
                _check_current_files(root,contract)
                if epoch == config['epochs_per_arm']:
                    state['phase'] = 'finished'
                else:
                    state.update(current_epoch=epoch+1,phase='training',cursor=0,train_samples=0,
                                 loss_sums={k:0. for k in LOSS_KEYS},epoch_active_seconds=0.)
                save()
        _require(state['optimizer_updates'] == contract['updates_per_arm'],'Unequal paired update budget')
        _atomic_torch_save(directory/'best_denoising.pt',dict(signature=signature,arm=arm,
            epoch=state['best_epoch'],base_epoch=99,base_checkpoint_sha256=contract['base_checkpoint_sha256'],
            validation_velocity_mse=state['best_loss'],model=state['best_weights']))
        files = [latest,directory/'best_denoising.pt',directory/'history.json',directory/'model_info.json',
                 *directory.glob('milestone_epoch_*.pt'),*(directory/'quality').glob('epoch_*.json')]
        result = dict(status='completed',signature=signature,arm=arm,completed_epochs=config['epochs_per_arm'],
            base_epoch=99,base_checkpoint_sha256=contract['base_checkpoint_sha256'],
            optimizer_updates=state['optimizer_updates'],best_denoising_additional_epoch=state['best_epoch'],
            best_validation_velocity_mse=state['best_loss'],history=state['history'],
            artifact_sha256={p.relative_to(directory).as_posix():_sha(p) for p in files},
            completed_at_utc=_utc(),automatic_scientific_checkpoint_selection=False,**FLAGS)
        atomic_json(directory/'result.json',result)
        return result
    except BaseException as error:
        if isinstance(error,KeyboardInterrupt) and safe: save()
        atomic_json(output/'progress.json',dict(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
            arm=arm,phase=state['phase'],current_epoch=state['current_epoch'],
            error=f'{type(error).__name__}: {error}',resume_from=str(latest),updated_at_utc=_utc(),**FLAGS))
        raise


def run_training_queue(root):
    import torch
    from .c_generator_pilot import _runtime_identity
    from .c_generator_training_data import open_training_data
    root = Path(root).resolve(); config,binding = _prepare(root); output = root/OUTPUT
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(),'Unsafe fine-tune output')
    _require(shutil.disk_usage(root).free >= 3*1024**3,'Need 3 GiB free for snapshots and resume')
    _require(torch.cuda.is_available(),'CUDA required; no automatic CPU fallback')
    torch.set_num_threads(config['cpu_threads'])
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    contract = {**binding,'runtime':_runtime_identity('cuda')}
    stop = [False]
    def request_stop(signum,frame):
        stop[0]=True; print('Stop requested; saving at the next safe boundary.',flush=True)
    old_handler = signal.signal(signal.SIGINT,request_stop)
    try:
        with _queue_lock(output):
            signature = _bind_manifest(root,output,contract)
            if (output/'summary.json').exists():
                summary = _read(output/'summary.json')
                _require(summary['status']=='completed' and summary['signature']==signature,'Completion identity changed')
                for arm in ARMS: _require(_completed(output/arm,signature,arm,config,contract) is not None,'Missing completed arm')
                for p,digest in summary['artifact_sha256'].items():
                    _require(_sha(output/p)==digest,'Completed queue artifact changed')
                print('Both fine-tunes already complete; no training repeated.',flush=True)
                return summary
            atomic_json(output/'estimate.json',binding['estimate'])
            cooling=CoolingBudget(output/'cooling.json',config['work_seconds'],config['rest_seconds'],cancelled=lambda:stop[0])
            try:
                cooling.check()
                with open_training_data(root) as data:
                    panel=data.choose_quality_positions(config['quality']['panel_count'],config['quality']['panel_seed'])
                    old_panel=_read(root/'artifacts/c_generator_training_v1/quality_panel.json')
                    _require(panel.tolist()==old_panel['validation_positions']
                        and data.validation.source_indices[panel].tolist()==old_panel['source_indices'],'Fixed panel changed')
                    atomic_json(output/'quality_panel.json',dict(old_panel,signature=signature))
                    results=[]
                    for arm in ARMS:
                        results.append(_train_one(root,output,arm,data,panel,config,signature,cooling,lambda:stop[0],contract))
                        gc.collect(); torch.cuda.empty_cache()
                    cooling.finish(); parent._verify_data_bindings(root,contract); _write_comparison(output)
                    artifacts={p.relative_to(output).as_posix():_sha(p) for p in
                        [output/'estimate.json',output/'quality_panel.json',output/'comparison.csv',
                         *(output/'base'/'quality').glob('epoch_*.json'),*[output/a/'result.json' for a in ARMS]]}
                    summary=dict(status='completed',signature=signature,arms=results,cooling=cooling.snapshot(),
                        artifact_sha256=artifacts,completed_at_utc=_utc(),**FLAGS)
                    atomic_json(output/'summary.json',summary)
                    atomic_json(output/'progress.json',dict(status='completed',arms_completed=2,**FLAGS))
                    print('Both fine-tunes complete:',output/'comparison.csv',flush=True)
                    return summary
            finally: cooling.flush()
    finally: signal.signal(signal.SIGINT,old_handler)
