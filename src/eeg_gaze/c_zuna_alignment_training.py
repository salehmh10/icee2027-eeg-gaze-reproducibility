"""Full-trajectory readiness and reproducible, optimizer-boundary training."""
from __future__ import annotations

import math
import statistics
import time

import numpy as np
import torch

from .c_generator_control import atomic_json
from .c_generator_training import _read, _sha, _signature, _require, _utc, _atomic_torch_save
from .c_zuna_data import PreparedRole
from .c_zuna_sampling import load_model, euler_from_noise
from .c_zuna_training import runtime, flow_loss, optimizer_for, apply_warmup, _tensor_digest
from .c_zuna_alignment_loss import differentiable_euler
from .c_zuna_alignment_reference import ReferenceBank, balanced_order, auxiliary_rows, random_seed, subject_groups


def effective_config(train, config):
    return dict(train, **{k:config[k] for k in ('seed','adapter_learning_rate',
        'pretrained_modulation_learning_rate','weight_decay','warmup_optimizer_steps','gradient_clip_norm')})


def condition_tensors(training, rows, device):
    return tuple(torch.from_numpy(np.array(training.arrays[k][rows],copy=True)).to(device) for k in ('xy','subject'))


def auxiliary_losses(model, training, reference, config, train_config, device, update, steps, boundary):
    fake_rows, real_rows = auxiliary_rows(training.arrays['subject'],config,update)
    xy, subject = condition_tensors(training,fake_rows,device)
    real_xy, real_subject = condition_tensors(training,real_rows,device)
    real = reference.rows(real_rows,device)
    generator = torch.Generator(device=device).manual_seed(random_seed(config['seed'],4,update))
    noise = torch.randn((len(fake_rows),train_config['channels'],256),generator=generator,device=device)*train_config['noise_sigma']
    fake = differentiable_euler(model,noise,xy,subject,steps=steps,boundary=boundary)
    losses = reference.loss(fake,xy,subject,real['r'],real['a'],real_xy,real_subject)
    if not all(bool(torch.isfinite(value)) for value in losses.values()):
        raise RuntimeError('Nonfinite auxiliary loss; no optimizer update applied')
    return losses


def gradient_statistics(grads, named):
    total = 0.
    families = dict(gaze=0.,subject=0.,lora=0.)
    for grad,(name,_) in zip(grads,named):
        if grad is None:
            continue
        if not bool(torch.isfinite(grad).all()):
            raise RuntimeError('Nonfinite readiness gradients')
        squared = float(grad.float().square().sum())
        total += squared
        if name.startswith(('conditions.gaze.','conditions.global_gaze.')):
            families['gaze'] += squared
        if name.startswith(('conditions.subject','conditions.global_subject.')):
            families['subject'] += squared
        if name.endswith(('.a','.b')):
            families['lora'] += squared
    if not math.isfinite(total) or total <= 0:
        raise RuntimeError('Disconnected or nonfinite gradient objective')
    return dict(total=math.sqrt(total),**{k:math.sqrt(v) for k,v in families.items()})


def parameter_digest(model):
    return _signature({k:_tensor_digest(v) for k,v in model.trainable_state().items()})


def surrogate_readiness(model,training,reference,c,train,device,cooling):
    ids,groups = subject_groups(training.arrays['subject'])
    _require(len(ids) == c['sampler_probe_subjects'], 'Expected all 20 TRAIN IDs in sampler check')
    rows = np.asarray([g[0] for g in groups])
    long_features, noises, conditions = [], [], []
    model.eval()
    seconds = []
    with torch.no_grad():
        for begin in range(0,len(rows),c['batch_size']):
            cooling.check()
            xy,subject = condition_tensors(training,rows[begin:begin+c['batch_size']],device)
            rng = torch.Generator(device=device).manual_seed(random_seed(c['seed'],5,begin))
            noise = torch.randn((len(xy),train['channels'],256),generator=rng,device=device)*train['noise_sigma']
            torch.cuda.synchronize()
            start = time.perf_counter()
            baseline = euler_from_noise(model,noise,xy,subject,steps=c['evaluation_steps'])
            torch.cuda.synchronize()
            seconds.append(time.perf_counter()-start)
            long_features.append(reference.loss.features(baseline))
            noises.append(noise)
            conditions.append((xy,subject))
        reports = []
        for steps in c['sampler_step_candidates']:
            differences = dict(r=[],a=[])
            for noise,(xy,subject),long in zip(noises,conditions,long_features):
                cooling.check()
                short = euler_from_noise(model,noise,xy,subject,steps=steps)
                features = reference.loss.features(short)
                for key in differences:
                    differences[key].extend(torch.linalg.vector_norm(features[key]-long[key],dim=1).cpu().tolist())
            accepted = all(np.mean(v) <= c['surrogate_max_mean_feature_rms']
                           and max(v) <= c['surrogate_max_subject_feature_rms'] for v in differences.values())
            record = dict(steps=steps,passed=bool(accepted),per_subject_feature_rms=differences,
                          subject_indices=ids.tolist(),mean_feature_rms={k:float(np.mean(v)) for k,v in differences.items()})
            reports.append(record)
            print(f'Sampler surrogate {steps} vs 100: {record["mean_feature_rms"]}; passed={accepted}',flush=True)
            if accepted:
                return steps, reports, sum(seconds)/len(rows)
    raise RuntimeError(f'Neither 16 nor 32 steps passed the frozen TRAIN feature-fidelity guard: {reports}. No training started; inspect readiness_failure.json.')


def readiness(root,contract,train,output,cooling,reference_info):
    c,signature = contract['config'],_signature(contract)
    path = output/'readiness.json'
    reference_sha = _sha(output/'reference/manifest.json')
    if path.exists():
        result = _read(path)
        _require(result['status'] == 'passed' and result['signature'] == signature
                 and result['reference_manifest_sha256'] == reference_sha,'Readiness binding differs')
        print('Reusing completed, bound readiness and frozen loss weights.',flush=True)
        return result
    model = None
    phase = 'initialization'
    try:
        device = runtime(effective_config(train,c))
        model = load_model(root,contract['base'],train,device)
        training = PreparedRole(root,train,'train')
        reference = ReferenceBank(root,output,c,train,device)
        before = parameter_digest(model)
        phase = 'sampler_fidelity'
        steps, comparisons, sample_seconds = surrogate_readiness(model,training,reference,c,train,device,cooling)
        phase = 'gradient_calibration'
        named = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
        parameters = [p for _,p in named]
        # Account for Adam's future first/second moments without optimizer.step().
        moments = [torch.zeros_like(p) for p in parameters for _ in range(2)]
        torch.cuda.reset_peak_memory_stats()
        model.train()
        stats, flow_times = [], []
        order = balanced_order(training.arrays['subject'],c['draws_per_epoch'],c['seed'],0)
        for i in range(c['calibration_batches']):
            cooling.check()
            model.zero_grad(set_to_none=True)
            batch = training.batch(order[i*c['batch_size']:(i+1)*c['batch_size']],device)
            torch.cuda.synchronize()
            began = time.perf_counter()
            flow = flow_loss(model,batch,random_seed(c['seed'],6,i),train,device)
            flow_stats = gradient_statistics(torch.autograd.grad(flow,parameters,allow_unused=True),named)
            torch.cuda.synchronize()
            flow_times.append(time.perf_counter()-began)
            losses = auxiliary_losses(model,training,reference,c,train,device,2000000+i,steps,cooling.check)
            r_stats = gradient_statistics(torch.autograd.grad(losses['r'],parameters,retain_graph=True,allow_unused=True),named)
            a_stats = gradient_statistics(torch.autograd.grad(losses['a'],parameters,allow_unused=True),named)
            _require(all(r_stats[k]+a_stats[k] > 0 for k in ('gaze','subject','lora')), 'Auxiliary condition/LoRA gradient path disconnected')
            stats.append(dict(flow=flow_stats,r=r_stats,a=a_stats))
            print(f'Gradient calibration {i+1}/{c["calibration_batches"]}; optimizer updates=0',flush=True)
        weights = {key:float(fraction * statistics.median(s['flow']['total']/s[key]['total'] for s in stats))
                   for key,fraction in (('r',c['spatial_gradient_fraction']),('a',c['subject_gradient_fraction']))}
        _require(all(math.isfinite(w) and 0 < w <= c['maximum_calibrated_weight'] for w in weights.values()),
                 f'Unusable calibrated weights {weights}; inspect gradients, do not clip silently')
        # Probe exactly the combined training backward, not just separate losses.
        phase = 'combined_backward'
        combined_times = []
        for i in range(2):
            cooling.check()
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            began = time.perf_counter()
            loss = flow_loss(model,training.batch(order[:c['batch_size']],device),random_seed(c['seed'],7,i),train,device)
            loss.backward()
            aux = auxiliary_losses(model,training,reference,c,train,device,3000000+i,steps,cooling.check)
            (weights['r']*aux['r']+weights['a']*aux['a']).backward()
            gradient_statistics([p.grad for p in parameters],named)
            torch.nn.utils.clip_grad_norm_(parameters,c['gradient_clip_norm'],error_if_nonfinite=True)
            torch.cuda.synchronize()
            combined_times.append(time.perf_counter()-began)
        peak = torch.cuda.max_memory_allocated()
        model.zero_grad(set_to_none=True)
        _require(parameter_digest(model) == before,'Readiness changed trainable weights')
        updates = c['draws_per_epoch']//c['batch_size']
        flow_seconds = statistics.median(flow_times)
        extra = max(0.,statistics.median(combined_times)-flow_seconds)
        # Diagnostics include full validation-flow pass and 100 Euler100 samples.
        diagnostics = 2051*sample_seconds/c['evaluation_steps'] + 100*sample_seconds
        control_epoch = updates*flow_seconds + diagnostics
        targeted_epoch = control_epoch + math.ceil(updates/c['auxiliary_every'])*extra
        active = c['max_epochs']*(control_epoch+targeted_epoch)+1000*sample_seconds
        result = dict(status='passed',signature=signature,reference_manifest_sha256=reference_sha,
                      selected_surrogate_steps=steps,surrogate_comparisons=comparisons,
                      weights=weights,gradient_calibration=stats,flow_step_seconds=flow_times,
                      combined_step_seconds=combined_times,peak_allocated_bytes_with_optimizer_moments=peak,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(),gpu=torch.cuda.get_device_name(device),
                      total_vram_bytes=torch.cuda.get_device_properties(device).total_memory,
                      parameters_unchanged=True,parameter_digest=before,optimizer_updates=0,test_accessed=False,
                      train_only_generated_windows=20*(1+len(comparisons))+(c['calibration_batches']+2)*c['auxiliary_generated'],
                      estimated_control_epoch_minutes=control_epoch/60,estimated_targeted_epoch_minutes=targeted_epoch/60,
                      estimated_remaining_both_arms_with_evaluation_and_cooling_hours=[active/3600*7/6*1.15,active/3600*7/6*1.4],
                      estimate_note='Short probes, no optimizer update; sustained thermal behavior and epoch IO remain uncertain.',
                      created_at_utc=_utc())
        atomic_json(path,result)
        print(f'Readiness passed; steps={steps}, fixed weights={weights}; remaining estimate (hours)={result["estimated_remaining_both_arms_with_evaluation_and_cooling_hours"]}',flush=True)
        del moments
        return result
    except Exception as exc:
        atomic_json(output/'readiness_failure.json',dict(signature=signature,phase=phase,
            error=f'{type(exc).__name__}: {exc}',optimizer_updates=0,training_started=False,created_at_utc=_utc()))
        raise
    finally:
        del model
        torch.cuda.empty_cache()
        cooling.flush()


def new_state():
    return dict(epoch=1,cursor=0,optimizer_updates=0,flow_sum=0.,count=0,
                aux_r_sum=0.,aux_a_sum=0.,aux_count=0,history=[])


def train_arm(root,contract,train,output,cooling,ready,arm):
    from .c_zuna_alignment_validation import monitor_epoch, choose_candidate
    c,signature = contract['config'],_signature(contract)
    directory = output/arm
    directory.mkdir(parents=True,exist_ok=True)
    ready_sha = _sha(output/'readiness.json')
    identity = dict(signature=signature,arm=arm,readiness_sha256=ready_sha)
    finished = directory/'result.json'
    if finished.exists():
        result = _read(finished)
        _require(result['identity'] == identity,'Completed arm binding differs')
        for relative,digest in result['sha256'].items():
            _require(_sha(directory/relative) == digest,'Completed arm checkpoint/report changed')
        print(f'{arm}: already complete; no training restarted.',flush=True)
        return result
    device = runtime(effective_config(train,c))
    model = load_model(root,contract['base'],train,device)
    optimizer = optimizer_for(model,effective_config(train,c))
    training,validation = PreparedRole(root,train,'train'),PreparedRole(root,train,'validation')
    reference = ReferenceBank(root,output,c,train,device) if arm == 'targeted' else None
    state = new_state()
    latest = directory/'latest.pt'
    if latest.exists():
        saved = torch.load(latest,map_location='cpu',weights_only=True)
        _require(saved['identity'] == identity,'Resume binding differs')
        model.load_trainable_state(saved['adapters'])
        optimizer.load_state_dict(saved['optimizer'])
        state = saved['state']
        del saved
        print(f'{arm}: resuming epoch {state["epoch"]}, draw {state["cursor"]}, update {state["optimizer_updates"]}',flush=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    last_save = last_log = cooling.snapshot()['total_work_seconds']

    def save():
        nonlocal last_save
        _atomic_torch_save(latest,dict(identity=identity,adapters=model.trainable_state(),optimizer=optimizer.state_dict(),state=state))
        atomic_json(directory/'history.json',state['history'])
        atomic_json(directory/'progress.json',dict(identity=identity,epoch=state['epoch'],cursor=state['cursor'],
            optimizer_updates=state['optimizer_updates'],updated_at_utc=_utc()))
        cooling.flush()
        last_save = cooling.snapshot()['total_work_seconds']

    def boundary():
        nonlocal last_log
        cooling.check(before_rest=save)
        active = cooling.snapshot()['total_work_seconds']
        if active-last_save >= c['checkpoint_active_seconds']:
            save()
        if active-last_log >= c['log_active_seconds']:
            print(f'{arm}: epoch {state["epoch"]}/{c["max_epochs"]}, draws={state["cursor"]}/{c["draws_per_epoch"]}, updates={state["optimizer_updates"]}, flow={state["flow_sum"]/max(1,state["count"]):.6f}',flush=True)
            last_log = active

    try:
        if not latest.exists():
            save()
        while state['epoch'] <= c['max_epochs']:
            model.train()
            order = balanced_order(training.arrays['subject'],c['draws_per_epoch'],c['seed'],state['epoch'])
            while state['cursor'] < len(order):
                boundary()
                start,end = state['cursor'],min(state['cursor']+c['batch_size'],len(order))
                optimizer.zero_grad(set_to_none=True)
                apply_warmup(optimizer,state['optimizer_updates'],effective_config(train,c))
                flow = flow_loss(model,training.batch(order[start:end],device),
                    random_seed(c['seed'],8,state['epoch'],start),train,device)
                if not bool(torch.isfinite(flow)):
                    raise RuntimeError('Nonfinite flow loss; no optimizer update applied')
                flow.backward()
                aux = None
                next_update = state['optimizer_updates']+1
                if arm == 'targeted' and next_update % c['auxiliary_every'] == 0:
                    aux = auxiliary_losses(model,training,reference,c,train,device,next_update,
                                           ready['selected_surrogate_steps'],boundary)
                    ramp = min(1.,next_update/(c['auxiliary_ramp_epochs']*len(order)/c['batch_size']))
                    (ramp*(ready['weights']['r']*aux['r']+ready['weights']['a']*aux['a'])).backward()
                torch.nn.utils.clip_grad_norm_(parameters,c['gradient_clip_norm'],error_if_nonfinite=True)
                # SIGINT only sets a flag; commit the entire optimizer boundary.
                optimizer.step()
                state['cursor'] = end
                state['optimizer_updates'] = next_update
                state['flow_sum'] += float(flow.detach())*(end-start)
                state['count'] += end-start
                if aux is not None:
                    state['aux_r_sum'] += float(aux['r'].detach())
                    state['aux_a_sum'] += float(aux['a'].detach())
                    state['aux_count'] += 1
            save()
            epoch_path = directory/f'epoch_{state["epoch"]:03d}.pt'
            # Reuse a committed epoch file on interruption during validation.
            if not epoch_path.exists():
                _atomic_torch_save(epoch_path,dict(identity=identity,epoch=state['epoch'],
                    optimizer_updates=state['optimizer_updates'],adapters=model.trainable_state()))
            else:
                existing = torch.load(epoch_path,map_location='cpu',weights_only=True)
                _require(existing['identity'] == identity and existing['epoch'] == state['epoch']
                         and existing['optimizer_updates'] == state['optimizer_updates'],'Epoch checkpoint identity differs')
                _require(all(torch.equal(v,existing['adapters'][k]) for k,v in model.trainable_state().items()),
                         'Epoch checkpoint weights differ from resumed optimizer state')
                del existing
            model.eval()
            validation_sum = 0.
            with torch.no_grad():
                for start in range(0,len(validation),train['validation_batch_size']):
                    boundary()
                    rows = np.arange(start,min(start+train['validation_batch_size'],len(validation)))
                    loss = flow_loss(model,validation.batch(rows,device),train['validation_seed']+start,train,device)
                    if not bool(torch.isfinite(loss)):
                        raise RuntimeError('Nonfinite validation flow loss')
                    validation_sum += float(loss)*len(rows)
            quality = monitor_epoch(root,contract,train,output,arm,state['epoch'],model,cooling,boundary)
            record = dict(epoch=state['epoch'],optimizer_updates=state['optimizer_updates'],
                train_flow_mse=state['flow_sum']/state['count'],validation_flow_mse=validation_sum/len(validation),
                auxiliary_updates=state['aux_count'],
                mean_spatial_mmd=state['aux_r_sum']/state['aux_count'] if state['aux_count'] else None,
                mean_subject_mmd=state['aux_a_sum']/state['aux_count'] if state['aux_count'] else None,
                quality=quality['selection'],total_active_seconds=cooling.snapshot()['total_work_seconds'])
            state['history'].append(record)
            print(f'{arm}: completed epoch {state["epoch"]}; quality={quality["selection"]}',flush=True)
            state['epoch'] += 1
            state.update(cursor=0,flow_sum=0.,count=0,aux_r_sum=0.,aux_a_sum=0.,aux_count=0)
            save()
        selected = choose_candidate(state['history'])
        selected_epoch = selected['epoch'] if selected is not None else None
        committed = [latest,directory/'history.json',*sorted(directory.glob('epoch_*.pt'))]
        for monitor in sorted(directory.glob('monitor_epoch_*')):
            committed.extend(monitor/p for p in ('report.json','features.npz','conditions.npz','bank/eeg.npy'))
        result = dict(status='completed',identity=identity,optimizer_updates=state['optimizer_updates'],
                      completed_epochs=c['max_epochs'],selected_epoch=selected_epoch,
                      selection_status='guarded_development_candidate' if selected is not None else 'no_checkpoint_passed_guards',
                      scientific_winner=False,predictor_evaluated=False,test_accessed=False,
                      checkpoint_note='Adapters require the pinned public decoder; selection uses 100-row inner validation, not TEST.',
                      sha256={p.relative_to(directory).as_posix():_sha(p) for p in committed},
                      completed_at_utc=_utc())
        atomic_json(finished,result)
        return result
    except KeyboardInterrupt:
        save()
        print(f'{arm}: paused at a resumable optimizer boundary.',flush=True)
        raise
    except Exception as exc:
        # Never overwrite the last good checkpoint after an optimizer/OOM error.
        atomic_json(directory/'failure.json',dict(identity=identity,error=f'{type(exc).__name__}: {exc}',
            latest_saved_checkpoint=str(latest),updated_at_utc=_utc()))
        raise
    finally:
        del model,optimizer,reference
        torch.cuda.empty_cache()
        cooling.flush()
