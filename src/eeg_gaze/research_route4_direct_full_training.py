"""Versioned Route4 CUDA training, epoch-boundary resume and distinct metrics.

No function is called on import. Pretrained assets are local-only. Neither
training nor evaluation accepts test data. Partial epochs are replayed after
Ctrl+C; optimizer, scheduler, scaler and all RNG states resume together.
Bitwise CUDA replay is not claimed: SDPA kernels have not been tested for that.
"""
from __future__ import annotations

import gc
import math
import os
import platform
import random
import shutil
import time
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import torch

from .regression_metrics import regression_metrics
from .training_state import atomic_torch_save, capture_rng, restore_rng
from .research_route4_direct_full_common import (
    FLAGS, ROOT, config_path, digest, load_prepared, partition_names, read_json,
    require, route_dir, run_dir, snapshot_sources, source_hashes, verified_assets,
    verify_run, write_json,
)
from .research_routes_data import TransformedDataset, fit_transform, open_views, validate_transform


def runtime(settings):
    require(torch.cuda.is_available(), 'CUDA is required; CPU fallback is disabled')
    return {'python': platform.python_version(), 'torch': str(torch.__version__),
            'numpy': str(np.__version__), 'transformers': version('transformers'),
            'safetensors': version('safetensors'), 'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(), 'gpu': torch.cuda.get_device_name(0),
            'vram_bytes': torch.cuda.get_device_properties(0).total_memory,
            'cpu_threads': settings['cpu_threads'], 'amp': settings['amp'],
            'amp_dtype': settings.get('amp_dtype', 'float16'),
            'cudnn_deterministic': True, 'cudnn_benchmark': False, 'tf32': False,
            'resume_claim': 'Restored epoch-boundary state; bitwise CUDA replay unverified'}


def seed_all(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def settings_for(config, profile):
    values = dict(config['training'])
    values.update(config['profiles'][profile])
    require(values['effective_batch_size'] >= values['micro_batch_size'] > 0,
            'Invalid effective/micro batch sizes')
    require(values['amp_dtype'] == 'float16' and values['num_workers'] == 0,
            'This revision registers float16 AMP and one loader process only')
    return values


def build_model(route, spec, config, transform, asset_dir):
    spec = {key: value for key, value in spec.items() if key != 'stage'}
    if route == 'route1':
        from .research_route1_models import build_route1_model
        return build_route1_model(spec, channels=128, samples=500, asset_dir=asset_dir)
    from .research_route4_models import build_route4_model
    resolved = {**config['model_defaults'], **spec, 'rms_scale': transform['rms_scale']}
    return build_route4_model(resolved, channels=128, samples=500,
                              anchors=transform['anchors'] if spec['variant'] == 'population' else None)


def make_optimizer(model, config, profile, settings, spec):
    cls = {'Adam': torch.optim.Adam, 'AdamW': torch.optim.AdamW}[settings['optimizer']]
    optimizer = cls(model.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    scheduler = None
    if profile == 'paper' and spec.get('pretrained', False):
        policy = config['paper_schedule']
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                    step_size=policy['pretrained_step_size'], gamma=policy['pretrained_gamma'])
    return optimizer, scheduler


def evaluate(model, loader, subjects, *, amp):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for eeg, target in loader:
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp):
                predicted = model(eeg.to('cuda', non_blocking=True))
            require(predicted.shape == target.shape and bool(torch.isfinite(predicted).all()),
                    'Nonfinite or invalid validation prediction')
            predictions.append(predicted.float().cpu().numpy())
            targets.append(target.numpy())
    return regression_metrics(np.concatenate(predictions), np.concatenate(targets),
                              pixels_per_mm=2.0, subject_ids=subjects)


def train_epoch(model, loader, optimizer, scaler, settings):
    """Accumulate exact sample-weighted MSE, including the last short batch.

    A loader batch is one effective optimizer step. Physical microbatches alter
    BatchNorm statistics; this operational difference is explicitly recorded.
    Loss arithmetic stays float32 even when the model uses AMP.
    """
    model.train()
    total_squared, count, skipped = 0.0, 0, 0
    micro = settings['micro_batch_size']
    for eeg, target in loader:
        optimizer.zero_grad(set_to_none=True)
        effective_count = len(target)
        for start in range(0, effective_count, micro):
            x = eeg[start:start + micro].to('cuda', non_blocking=True)
            y = target[start:start + micro].to('cuda', non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=settings['amp']):
                predicted = model(x)
            require(predicted.shape == y.shape, 'Unexpected model output shape')
            sum_squared = (predicted.float() - y.float()).square().sum()
            require(bool(torch.isfinite(sum_squared)), 'Nonfinite training loss')
            scaler.scale(sum_squared / (effective_count * 2)).backward()
            total_squared += float(sum_squared.detach())
            count += len(y)
        scaler.unscale_(optimizer)
        clip = settings.get('gradient_clip_norm')
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=not settings['amp'])
        if not settings['amp']:
            require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
                    'Nonfinite gradients without AMP')
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < old_scale)
    require(count == len(loader.dataset), 'An epoch omitted or repeated training rows')
    require(skipped < len(loader), 'Every optimizer step overflowed; inspect input scales/precision')
    return total_squared / (count * 2), count, skipped


def _record_checkpoint(record, checkpoint):
    for name in ('history', 'best_epoch', 'best_validation_mse', 'best_validation_metrics',
                 'stale_epochs', 'elapsed_seconds'):
        record[name] = checkpoint[name]
    record['last_complete_epoch'] = checkpoint['epoch']
    record['last_epoch_validation_metrics'] = checkpoint['history'][-1]['validation_metrics']


def _save_best(checkpoint, directory):
    atomic_torch_save({'schema_version': 1, 'binding': checkpoint['binding'],
                      'model': checkpoint['best_model'], 'epoch': checkpoint['best_epoch'],
                      'validation_metrics': checkpoint['best_validation_metrics'], **FLAGS}, directory / 'best.pt')


def _restore(checkpoint, binding, model, optimizer, scheduler, scaler, generators):
    require(checkpoint.get('schema_version') == 1 and checkpoint.get('binding') == binding,
            'Checkpoint code/data/environment/assets/run binding changed')
    require(all(checkpoint.get(k) is False for k in FLAGS), 'Checkpoint violates test policy')
    epoch, history = checkpoint['epoch'], checkpoint['history']
    settings = binding['settings']
    require(isinstance(epoch, int) and not isinstance(epoch, bool)
            and 1 <= epoch <= settings['max_epochs'], 'Resume epoch outside registered budget')
    require([r['epoch'] for r in history] == list(range(1, epoch + 1)),
            'Invalid complete-epoch history')
    best, best_epoch, stale = math.inf, 0, 0
    patience = settings['patience']
    for row in history:
        value = row['validation_metrics']['mse_px2']
        require(math.isfinite(value) and value >= 0, 'Invalid resume validation metric')
        if value < best:
            best, best_epoch, stale = value, row['epoch'], 0
        else:
            stale += 1
        require(not (patience is not None and stale >= patience and row['epoch'] < epoch),
                'Resume checkpoint continued beyond stopping rule')
    require(checkpoint['best_validation_mse'] == best and checkpoint['best_epoch'] == best_epoch
            and checkpoint['best_validation_metrics'] == history[best_epoch - 1]['validation_metrics']
            and checkpoint['stale_epochs'] == stale, 'Resume best epoch/metric/counters disagree')
    expected_finished = epoch == settings['max_epochs'] or (patience is not None and stale >= patience)
    require(checkpoint['training_finished'] is expected_finished, 'Resume stopping flag disagrees with history')
    require((scheduler is None) == (checkpoint['scheduler'] is None), 'Scheduler mismatch')
    model.load_state_dict(checkpoint['model'], strict=True)
    optimizer.load_state_dict(checkpoint['optimizer'])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint['scheduler'])
    scaler.load_state_dict(checkpoint['scaler'])
    restore_rng(checkpoint['rng'], generators)


def run_job(route, profile, experiment, seed, *, fold=None, resume='auto', restart_empty=False):
    """Called under the workflow's OS lock. Never schedules another route."""
    require(resume in ('auto', 'never'), 'Unknown resume policy')
    config = read_json(config_path(route))
    prepared = load_prepared(route)
    from .research_route4_direct_full_workflow import training_gate
    gate_hash = training_gate(route, profile, experiment)
    destination = run_dir(route, profile, experiment, seed, fold)
    record_path, last_path = destination / 'run.json', destination / 'last.pt'
    if record_path.exists() and read_json(record_path).get('status') == 'completed':
        result = verify_run(route, profile, experiment, seed, fold)
        require(result['binding']['gate_sha256'] == gate_hash, 'Completed run selection gate changed')
        print(f'SKIP verified completed: {route}/{profile}/{experiment}/seed_{seed}', flush=True)
        return result
    do_resume = last_path.is_file()
    if do_resume:
        require(resume == 'auto' and record_path.is_file(),
                f'Resume is required for existing checkpoint: {last_path}')
    elif destination.exists():
        require(restart_empty and record_path.exists()
                and read_json(record_path).get('last_complete_epoch', 0) == 0,
                f'Zero-epoch attempt exists: {destination}. Review it, then explicitly use --restart-empty.')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        preserved = route_dir(route) / 'empty_attempts' / f'{profile}_{experiment}_{seed}_{fold}_{stamp}'
        require(destination.resolve().is_relative_to(route_dir(route).resolve())
                and preserved.resolve().is_relative_to(route_dir(route).resolve()), 'Unsafe attempt preservation path')
        preserved.parent.mkdir(parents=True, exist_ok=True)
        destination.rename(preserved)
    spec = config['experiments'][experiment]
    settings = settings_for(config, profile)
    asset_dir, asset_hash = verified_assets(route, spec)
    env = runtime(settings)
    seed_all(seed, settings['cpu_threads'])
    train_name, validation_name = partition_names(profile, fold)
    record = read_json(record_path) if do_resume else {
        'schema_version': 1, 'route': route, 'profile': profile, 'experiment': experiment,
        'seed': seed, 'fold': fold, 'status': 'preparing', 'last_complete_epoch': 0,
        'history': [], 'settings': settings, 'environment': env, **FLAGS}
    destination.mkdir(parents=True, exist_ok=True)
    train_view = val_view = model = optimizer = scheduler = scaler = None
    completed = checkpoint = None
    try:
        if not do_resume:
            write_json(record_path, record)
            snapshot_sources(destination, prepared['code_sha256'])
        train_view, val_view = open_views(prepared, profile, fold)
        transform_path = destination / 'transform.json'
        if do_resume:
            require(digest(transform_path) == record['binding']['transform_sha256'], 'Resume transform changed')
            transform = read_json(transform_path)
        else:
            print('Fitting current-training-only preprocessing/anchors...', flush=True)
            transform = fit_transform(train_view, config,
                                      prepared['partitions'][train_name]['row_binding_sha256'])
            write_json(transform_path, transform)
        validate_transform(transform, config, prepared['partitions'][train_name]['row_binding_sha256'])
        binding = {'route': route, 'profile': profile, 'experiment': experiment, 'seed': seed, 'fold': fold,
                   'prepared_sha256': digest(route_dir(route) / 'prepared.json'),
                   'config_sha256': digest(config_path(route)), 'code_sha256': source_hashes(route),
                   'transform_sha256': digest(transform_path), 'assets_sha256': asset_hash,
                   'gate_sha256': gate_hash, 'settings': settings, 'environment': env,
                   'fit_partition_sha256': prepared['partitions'][train_name]['row_binding_sha256'],
                   'validation_partition_sha256': prepared['partitions'][validation_name]['row_binding_sha256']}
        if do_resume:
            require(record['binding'] == binding, 'Resume run metadata binding changed')
        record['binding'] = binding
        # Offline enforcement applies even if a dependency changes its defaults.
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        model = build_model(route, spec, config, transform, asset_dir).to('cuda')
        optimizer, scheduler = make_optimizer(model, config, profile, settings, spec)
        scaler = torch.amp.GradScaler('cuda', enabled=settings['amp'], init_scale=settings['amp_init_scale'])
        generators = {'train': torch.Generator().manual_seed(seed),
                      'validation': torch.Generator().manual_seed(seed + 1)}
        train_loader = torch.utils.data.DataLoader(TransformedDataset(train_view, transform),
                       batch_size=settings['effective_batch_size'], shuffle=True,
                       generator=generators['train'], num_workers=0, pin_memory=True, drop_last=False)
        val_loader = torch.utils.data.DataLoader(TransformedDataset(val_view, transform),
                     batch_size=settings['micro_batch_size'], shuffle=False,
                     generator=generators['validation'], num_workers=0, pin_memory=True, drop_last=False)
        parameter_count = sum(p.numel() for p in model.parameters())
        from .research_route4_direct_full_preflight import verify_preflight
        preflight = verify_preflight()
        require(parameter_count == preflight['parameter_counts'][experiment]
                and env == preflight['environment'], 'Model/runtime differs from synthetic preflight')
        # Reserve a conservative two-checkpoint atomic-save working margin.
        require(shutil.disk_usage(destination).free >= max(512 * 1024**2, parameter_count * 36),
                'Insufficient free disk for model/optimizer/best checkpoints and atomic replacement')
        best, stale, start, elapsed = math.inf, 0, 0, 0.0
        best_weights, best_metrics, best_epoch, history = None, None, 0, []
        if do_resume:
            checkpoint = torch.load(last_path, map_location='cpu', weights_only=True)
            _restore(checkpoint, binding, model, optimizer, scheduler, scaler, generators)
            completed = checkpoint
            start, elapsed = checkpoint['epoch'], checkpoint['elapsed_seconds']
            best, stale = checkpoint['best_validation_mse'], checkpoint['stale_epochs']
            best_weights, best_metrics = checkpoint['best_model'], checkpoint['best_validation_metrics']
            best_epoch, history = checkpoint['best_epoch'], list(checkpoint['history'])
            _record_checkpoint(record, checkpoint)
            _save_best(checkpoint, destination)
            if checkpoint['training_finished']:
                record.update(status='completed', recovered_completed_checkpoint=True,
                              best_checkpoint_sha256=digest(destination / 'best.pt'),
                              last_checkpoint_sha256=digest(last_path))
                write_json(record_path, record)
                return record
        record.update(status='running', process_id=os.getpid(), parameter_count=parameter_count,
                      train_samples=len(train_view), validation_samples=len(val_view),
                      model_design=getattr(model, 'design_metadata', getattr(model, 'route1_metadata', {})))
        write_json(record_path, record)
        print(f'Run: {destination}\nContinue checkpoint: {last_path}', flush=True)
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(start + 1, settings['max_epochs'] + 1):
            torch.cuda.synchronize()
            began = time.perf_counter()
            lr_used = optimizer.param_groups[0]['lr']
            train_mse, count, skipped = train_epoch(model, train_loader, optimizer, scaler, settings)
            metrics = evaluate(model, val_loader, val_view.subject_ids, amp=settings['amp'])
            require(metrics['sample_count'] == len(val_view), 'Validation sample count changed')
            value = metrics['mse_px2']
            improved = value < best
            if improved:
                best, stale, best_epoch, best_metrics = value, 0, epoch, metrics
                best_weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            else:
                stale += 1
            if scheduler is not None:
                scheduler.step()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - began
            elapsed += seconds
            history = [*history, {'epoch': epoch, 'learning_rate': lr_used, 'train_mse_px2': train_mse,
                       'validation_metrics': metrics, 'epoch_seconds': seconds, 'elapsed_seconds': elapsed,
                       'training_samples_seen': count, 'optimizer_steps_skipped_amp': skipped}]
            patience = settings['patience']
            finished = epoch == settings['max_epochs'] or (patience is not None and stale >= patience)
            checkpoint = {'schema_version': 1, 'binding': binding, 'model': model.state_dict(),
                          'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict() if scheduler else None,
                          'scaler': scaler.state_dict(), 'rng': capture_rng(generators), 'epoch': epoch,
                          'best_model': best_weights, 'best_epoch': best_epoch, 'best_validation_metrics': best_metrics,
                          'best_validation_mse': best, 'stale_epochs': stale, 'history': history,
                          'elapsed_seconds': elapsed, 'training_finished': finished, **FLAGS}
            # Authoritative atomic transaction contains both last and best.
            atomic_torch_save(checkpoint, last_path)
            completed = checkpoint
            if improved or not (destination / 'best.pt').exists():
                _save_best(checkpoint, destination)
            _record_checkpoint(record, checkpoint)
            record.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
            write_json(record_path, record)
            stop_text = 'disabled (fixed paper epochs)' if patience is None else f'{stale}/{patience}'
            print(f'Epoch {epoch:03d}/{settings["max_epochs"]} | Train RMSE: {math.sqrt(train_mse)/2:.2f} mm | '
                  f'Val RMSE: {metrics["coordinate_rmse_mm"]:.2f} mm | Best Val RMSE: {math.sqrt(best)/2:.2f} mm | '
                  f'Val MEE: {metrics["mean_euclidean_mm"]:.2f} mm | No improvement: {stop_text} | '
                  f'Epoch time: {seconds:.1f}s', flush=True)
            if finished:
                break
        record.update(status='completed', best_checkpoint_sha256=digest(destination / 'best.pt'),
                      last_checkpoint_sha256=digest(last_path))
        write_json(record_path, record)
        return record
    except BaseException as exc:
        if completed is not None:
            _record_checkpoint(record, completed)
        record.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error=f'{type(exc).__name__}: {exc}')
        write_json(record_path, record)
        raise
    finally:
        if val_view is not None:
            val_view.close()
        if train_view is not None:
            train_view.close()
        model = optimizer = scheduler = scaler = completed = checkpoint = None
        gc.collect()
        torch.cuda.empty_cache()
