"""Manual CUDA-only Part B development runs; no test loader or test CLI.

This code was prepared without execution at the user's request. Screening uses
only an inner, component-safe partition of A0 train. Full repeats use A0 train
and validation. Existing Part A files and checkpoints are never modified.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import scipy
import torch

from .part_b_common import (ROOT, CONFIG_PATH, OUTPUT_ROOT, code_hashes, digest,
                            load_prepared, snapshot_sources, write_json)
from .part_b_data import (apply_transform, fit_transform_state, load_views,
                          make_proxy_matrix, projection_for_model)
from .part_b_models import build_model
from .regression_metrics import regression_metrics
from .training_state import atomic_torch_save, capture_rng, restore_rng


@contextmanager
def exclusive_gpu_run():
    """An OS-held lock releases after Ctrl+C or a restart; stale PIDs are unused."""
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_ROOT / 'manual_gpu.lock'
    with path.open('a+b') as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError('Another Part B GPU command is active. Run one at a time.') from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class TransformedView(torch.utils.data.Dataset):
    def __init__(self, view, state):
        self.view, self.state = view, state

    def __len__(self):
        return len(self.view)

    def __getitem__(self, index):
        eeg, xy = self.view[index]
        return apply_transform(eeg, self.state), xy


def environment():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required. Use this project .venv; CPU fallback is disabled.')
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=str(np.__version__), scipy=str(scipy.__version__), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0),
                vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                cpu_threads=4)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def objective(output, target, settings):
    xy = output['xy']
    if xy.shape != target.shape or not torch.isfinite(xy).all():
        raise ValueError('Invalid XY predictions.')
    squared = (xy - target).square()
    mse = squared.mean()
    loss = mse
    if 'log_variance' in output:
        log_variance = output['log_variance']
        if log_variance.shape != xy.shape or not torch.isfinite(log_variance).all():
            raise ValueError('Invalid predictive log variance.')
        nll = 0.5 * (math.log(2 * math.pi) + log_variance + squared * torch.exp(-log_variance)).mean()
        loss = mse + settings['gaussian_nll_weight_px2'] * nll
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training objective.')
    return loss, mse


def evaluate(model, loader, subject_ids):
    model.eval()
    predictions, targets, log_variances = [], [], []
    with torch.no_grad():
        for eeg, xy in loader:
            output = model(eeg.to('cuda'))
            result = output['xy']
            if result.shape != xy.shape or not torch.isfinite(result).all():
                raise ValueError('Nonfinite or misshaped validation predictions.')
            predictions.append(result.cpu().numpy())
            targets.append(xy.numpy())
            if 'log_variance' in output:
                log_variances.append(output['log_variance'].cpu().numpy())
    predicted, expected = np.concatenate(predictions), np.concatenate(targets)
    metrics = regression_metrics(predicted, expected, pixels_per_mm=2.0, subject_ids=subject_ids)
    if log_variances:
        values = np.concatenate(log_variances).astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite validation uncertainty.')
        errors = predicted.astype(np.float64) - expected.astype(np.float64)
        sigma = np.exp(0.5 * values)
        metrics['uncertainty'] = {
            'gaussian_nll_per_coordinate_px': float(0.5 * np.mean(
                math.log(2 * math.pi) + values + errors**2 * np.exp(-values))),
            'marginal_95pct_coverage': float(np.mean(np.abs(errors) <= 1.959964 * sigma)),
            'mean_sigma_mm': float(np.mean(sigma) / 2.0),
            'interpretation': 'Marginal coordinate intervals; not joint 2D coverage.'}
    return metrics


def selected_finalists(prepared_digest):
    path = OUTPUT_ROOT / 'finalist_selection.json'
    if not path.is_file():
        raise ValueError('Use b_06_repeat_finalists.py --select EXPERIMENT before full repeats.')
    selected = json.loads(path.read_text(encoding='utf-8'))
    config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    choices = selected.get('selected_experiments')
    if (selected.get('status') != 'selected' or not isinstance(choices, list)
            or len(choices) != 2 or choices[0] != 'sf_raw' or choices[1] == 'sf_raw'
            or any(name not in config['experiments'] for name in choices)):
        raise ValueError('Finalist selection must contain sf_raw and one registered candidate.')
    if selected.get('config_sha256') != digest(CONFIG_PATH):
        raise ValueError('Finalist configuration binding changed.')
    if selected.get('prepared_sha256') != prepared_digest:
        raise ValueError('Finalist data binding changed.')
    if selected.get('code_and_protocol_sha256') != code_hashes():
        raise ValueError('Finalist code binding changed.')
    if any(selected.get(flag) is not False for flag in ('test_arrays_accessed', 'test_evaluated')):
        raise ValueError('Invalid finalist test policy.')
    # The selection writer verifies each screen run; keep its evidence immutable.
    evidence = selected.get('screen_run_bindings', {})
    expected_paths = {
        (OUTPUT_ROOT / 'runs/screen' / experiment / f'seed_{seed}' / 'run.json').relative_to(ROOT).as_posix()
        for experiment in config['experiments'] for seed in config['profiles']['screen']['seeds']}
    if set(evidence) != expected_paths:
        raise ValueError('Finalist selection must bind all eighteen registered screen runs.')
    for relative, binding in evidence.items():
        record_path = (ROOT / relative).resolve()
        if not record_path.is_relative_to((OUTPUT_ROOT / 'runs/screen').resolve()):
            raise ValueError('Unsafe screened-run evidence path.')
        if digest(record_path) != binding['run_json_sha256']:
            raise ValueError('A screen run changed after selection.')
        if digest(record_path.parent / 'best.pt') != binding['best_checkpoint_sha256']:
            raise ValueError('A screened best checkpoint changed after selection.')
        if digest(record_path.parent / 'last.pt') != binding['last_checkpoint_sha256']:
            raise ValueError('A screened last checkpoint changed after selection.')
    return selected, digest(path)


def synthetic_preflight(args, config, experiment, env):
    """Only user-invoked synthetic shape/memory/timing check, never EEG data."""
    if args.resume or args.restart_empty:
        raise ValueError('A synthetic preflight cannot resume/restart a data run.')
    seed_everything(args.seed)
    samples = 250 if experiment['preprocessing'] in ('downsample_250', 'train_rms250') else 500
    projection = None
    if experiment['model'] != 'spatial_filter_cnn':
        proxy = make_proxy_matrix()
        projection = dict(proxy_matrix=proxy, eeg_mean=np.zeros(128),
                          proxy_mean=np.zeros(len(proxy)), coefficients=np.zeros((128, len(proxy))))
    model = build_model(experiment['model'], time_samples=samples, projection=projection).to('cuda')
    settings = config['training']
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'],
                                  weight_decay=settings['weight_decay'])
    eeg = torch.randn(settings['batch_size'], 128, samples, device='cuda')
    target = torch.randn(settings['batch_size'], 2, device='cuda') * 100 + 300
    torch.cuda.reset_peak_memory_stats()
    durations = []
    model.train()
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss, _ = objective(model(eeg), target, settings)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings['gradient_clip_norm'], error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
    result = dict(kind='synthetic_preflight_only', experiment=args.experiment,
                  environment=env, code_and_protocol_sha256=code_hashes(),
                  parameter_count=sum(p.numel() for p in model.parameters()),
                  input_shape=list(eeg.shape), step_seconds=durations,
                  median_step_seconds_excluding_warmup=float(np.median(durations[1:])),
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  real_training_started=False, test_arrays_accessed=False, test_evaluated=False,
                  timing_limit='Synthetic steps exclude data loading, validation and epoch checkpoint writes.')
    write_json(OUTPUT_ROOT / 'preflight' / f'{args.experiment}.json', result)
    print(json.dumps(result, indent=2), flush=True)


def _save_best(checkpoint, destination):
    atomic_torch_save(dict(schema_version=1, binding=checkpoint['binding'],
                           model=checkpoint['best_model'], epoch=checkpoint['best_epoch'],
                           validation_metrics=checkpoint['best_validation_metrics'],
                           test_arrays_accessed=False, test_evaluated=False), destination / 'best.pt')


def _record_from_checkpoint(record, checkpoint):
    for key in ('history', 'best_epoch', 'best_validation_metrics', 'best_validation_mse',
                'stale_epochs', 'elapsed_seconds'):
        record[key] = checkpoint[key]
    record['last_complete_epoch'] = checkpoint['epoch']
    record['final_validation_metrics'] = checkpoint['history'][-1]['validation_metrics']


def run(args, config, prepared, env, selection_sha):
    experiment = config['experiments'][args.experiment]
    profile = config['profiles'][args.profile]
    settings = config['training']
    seed_everything(args.seed)
    destination = OUTPUT_ROOT / 'runs' / args.profile / args.experiment / f'seed_{args.seed}'
    last_path = destination / 'last.pt'
    if args.restart_empty:
        if args.resume or not destination.is_dir():
            raise ValueError('--restart-empty requires an existing zero-epoch attempt, without --resume.')
        if last_path.exists() or (destination / 'best.pt').exists():
            raise ValueError('A completed epoch exists. Resume last.pt instead of restarting.')
        old_record_path = destination / 'run.json'
        old_record = json.loads(old_record_path.read_text(encoding='utf-8')) if old_record_path.is_file() else {}
        if old_record.get('last_complete_epoch', 0) != 0 or old_record.get('history', []):
            raise ValueError('Only an attempt with no completed epoch may be restarted.')
        expected_root = (OUTPUT_ROOT / 'runs').resolve()
        if not destination.resolve().is_relative_to(expected_root):
            raise ValueError('Unsafe empty-attempt path.')
        preserved = OUTPUT_ROOT / 'empty_attempts' / args.profile / args.experiment / f'seed_{args.seed}' / str(time.time_ns())
        if not preserved.resolve().is_relative_to((OUTPUT_ROOT / 'empty_attempts').resolve()):
            raise ValueError('Unsafe preserved-attempt path.')
        preserved.parent.mkdir(parents=True, exist_ok=True)
        destination.rename(preserved)
        print(f'Preserved zero-epoch attempt: {preserved}; restarting from the same seed.', flush=True)
    prepared_sha = digest(OUTPUT_ROOT / 'prepared.json')
    comparison = dict(profile=args.profile, config_sha256=digest(CONFIG_PATH),
                      prepared_sha256=prepared_sha, code_and_protocol_sha256=code_hashes(),
                      selection_sha256=selection_sha)
    if args.resume:
        if args.resume.resolve() != last_path.resolve() or not last_path.is_file():
            raise ValueError(f'Resume must name this experiment/seed checkpoint: {last_path}')
        record = json.loads((destination / 'run.json').read_text(encoding='utf-8'))
        if record.get('comparison_binding') != comparison:
            raise ValueError('Resume code/config/preparation/finalist binding changed.')
        if record.get('status') == 'completed':
            raise ValueError('This run is already completed; it is not repeated or extended.')
    else:
        if destination.exists():
            raise ValueError(f'Run directory already exists: {destination}. Resume its last.pt; '
                             'if no epoch completed and no checkpoint exists, use --restart-empty.')
        destination.mkdir(parents=True)
        record = dict(schema_version=1, protocol_id=config['protocol_id'], profile=args.profile,
                      experiment=args.experiment, model=experiment['model'],
                      preprocessing=experiment['preprocessing'], seed=args.seed, status='preparing',
                      comparison_binding=comparison, environment=env,
                      max_epochs=profile['max_epochs'], patience=profile['patience'],
                      batch_size=settings['batch_size'], checkpoint_policy='best_validation_mse',
                      test_arrays_accessed=False, test_evaluated=False,
                      history=[], last_complete_epoch=0)
        snapshot_sources(destination, comparison['code_and_protocol_sha256'])
        write_json(destination / 'run.json', record)
    train_view = validation_view = None
    completed_checkpoint = None
    try:
        train_view, validation_view = load_views(ROOT, args.profile, prepared)
        transform_path = destination / 'transform.json'
        if args.resume:
            if digest(transform_path) != record['transform_sha256']:
                raise ValueError('Train-fitted preprocessing changed.')
            transform = json.loads(transform_path.read_text(encoding='utf-8'))
        else:
            print('Fitting preprocessing on authorized training rows only...', flush=True)
            fit_start = time.perf_counter()
            transform = fit_transform_state(train_view, experiment['preprocessing'], max_fit_samples=512)
            write_json(transform_path, transform)
            record['preprocessing_seconds'] = time.perf_counter() - fit_start
            record['transform_sha256'] = digest(transform_path)
        projection = None if experiment['model'] == 'spatial_filter_cnn' else projection_for_model(transform)
        model = build_model(experiment['model'], time_samples=transform['time_samples'], projection=projection).to('cuda')
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'],
                                      weight_decay=settings['weight_decay'])
        generators = {'train': torch.Generator().manual_seed(args.seed),
                      'validation': torch.Generator().manual_seed(args.seed + 1)}
        train_loader = torch.utils.data.DataLoader(TransformedView(train_view, transform),
            batch_size=settings['batch_size'], shuffle=True, num_workers=0,
            generator=generators['train'], drop_last=False)
        val_loader = torch.utils.data.DataLoader(TransformedView(validation_view, transform),
            batch_size=settings['batch_size'], shuffle=False, num_workers=0,
            generator=generators['validation'], drop_last=False)
        binding = dict(comparison=comparison, experiment=args.experiment, seed=args.seed,
                       environment=env, transform_sha256=record['transform_sha256'],
                       train_count=len(train_view), validation_count=len(validation_view),
                       train_subjects=sorted(set(train_view.subject_ids)),
                       validation_subjects=sorted(set(validation_view.subject_ids)))
        best, stale, start_epoch, elapsed = float('inf'), 0, 0, 0.0
        best_weights, best_metrics, best_epoch, history = None, None, 0, []
        if args.resume:
            checkpoint = torch.load(last_path, map_location='cpu', weights_only=True)
            if checkpoint.get('schema_version') != 1 or checkpoint.get('binding') != binding:
                raise ValueError('Full-state resume binding differs.')
            if any(checkpoint.get(flag) is not False for flag in ('test_arrays_accessed', 'test_evaluated')):
                raise ValueError('Checkpoint violates test policy.')
            if [row['epoch'] for row in checkpoint['history']] != list(range(1, checkpoint['epoch'] + 1)):
                raise ValueError('Checkpoint history is not consecutive.')
            model.load_state_dict(checkpoint['model'], strict=True)
            optimizer.load_state_dict(checkpoint['optimizer'])
            restore_rng(checkpoint['rng'], generators)
            completed_checkpoint = checkpoint
            best, stale = checkpoint['best_validation_mse'], checkpoint['stale_epochs']
            start_epoch, elapsed = checkpoint['epoch'], checkpoint['elapsed_seconds']
            best_weights = checkpoint['best_model']
            best_metrics, best_epoch = checkpoint['best_validation_metrics'], checkpoint['best_epoch']
            history = list(checkpoint['history'])
            _record_from_checkpoint(record, checkpoint)
            _save_best(checkpoint, destination)
            if checkpoint['training_finished']:
                record.update(status='completed', recovered_completed_checkpoint=True,
                              best_checkpoint_sha256=digest(destination / 'best.pt'),
                              last_checkpoint_sha256=digest(last_path))
                write_json(destination / 'run.json', record)
                return record
        record.update(status='running', process_id=os.getpid(), environment=env,
                      train_count=len(train_view), validation_count=len(validation_view),
                      parameter_count=sum(p.numel() for p in model.parameters()))
        write_json(destination / 'run.json', record)
        print(f'Run directory: {destination}', flush=True)
        print(f'Resume checkpoint: {last_path}', flush=True)
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(start_epoch + 1, profile['max_epochs'] + 1):
            epoch_start = time.perf_counter()
            model.train()
            train_mse_sum, count = 0.0, 0
            for eeg, target in train_loader:
                eeg, target = eeg.to('cuda'), target.to('cuda')
                optimizer.zero_grad(set_to_none=True)
                output = model(eeg)
                loss, mse = objective(output, target, settings)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings['gradient_clip_norm'], error_if_nonfinite=True)
                optimizer.step()
                train_mse_sum += float(mse.detach()) * len(target)
                count += len(target)
            if count != len(train_view):
                raise ValueError('Training sample count differs from the registered view.')
            metrics = evaluate(model, val_loader, validation_view.subject_ids)
            value = metrics['mse_px2']
            if not math.isfinite(value):
                raise ValueError('Nonfinite validation MSE.')
            improved = value < best
            if improved:
                best, stale, best_epoch, best_metrics = value, 0, epoch, metrics
                best_weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            else:
                stale += 1
            torch.cuda.synchronize()
            seconds = time.perf_counter() - epoch_start
            elapsed += seconds
            entry = dict(epoch=epoch, train_mse_px2=train_mse_sum / count,
                         validation_metrics=metrics, epoch_seconds=seconds, elapsed_seconds=elapsed,
                         training_samples_seen=count, validation_samples_seen=len(validation_view))
            next_history = [*history, entry]
            finished = stale >= profile['patience'] or epoch == profile['max_epochs']
            checkpoint = dict(schema_version=1, binding=binding, model=model.state_dict(),
                optimizer=optimizer.state_dict(), rng=capture_rng(generators), epoch=epoch,
                best_model=best_weights, best_epoch=best_epoch, best_validation_metrics=best_metrics,
                best_validation_mse=best, stale_epochs=stale, history=next_history,
                elapsed_seconds=elapsed, training_finished=finished,
                test_arrays_accessed=False, test_evaluated=False)
            # This single file contains both current and best weights. It is the
            # authoritative commit if power fails between separate report writes.
            atomic_torch_save(checkpoint, last_path)
            completed_checkpoint = checkpoint
            history = next_history
            if improved or not (destination / 'best.pt').exists():
                _save_best(checkpoint, destination)
            _record_from_checkpoint(record, checkpoint)
            record.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
            write_json(destination / 'run.json', record)
            print(f'Epoch {epoch:03d}/{profile["max_epochs"]} | '
                  f'Train RMSE: {math.sqrt(train_mse_sum / count) / 2:.2f} mm | '
                  f'Val RMSE: {metrics["coordinate_rmse_mm"]:.2f} mm | '
                  f'Best Val RMSE: {math.sqrt(best) / 2:.2f} mm | '
                  f'Val MEE: {metrics["mean_euclidean_mm"]:.2f} mm | '
                  f'No improvement: {stale}/{profile["patience"]} | Epoch time: {seconds:.1f}s', flush=True)
            if finished:
                break
        record.update(status='completed', best_checkpoint_sha256=digest(destination / 'best.pt'),
                      last_checkpoint_sha256=digest(last_path))
        write_json(destination / 'run.json', record)
        return record
    except BaseException as exc:
        if completed_checkpoint is not None:
            _record_from_checkpoint(record, completed_checkpoint)
        record.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error=f'{type(exc).__name__}: {exc}')
        write_json(destination / 'run.json', record)
        raise
    finally:
        if validation_view is not None:
            validation_view.close()
        if train_view is not None:
            train_view.close()


def main(argv=None, *, allowed_experiments=None, default_profile='screen', require_finalist=False):
    config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    allowed = tuple(allowed_experiments or config['experiments'])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=allowed, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--manual-run', action='store_true')
    parser.add_argument('--resume', type=Path, help='This run last.pt; repeats an interrupted partial epoch.')
    parser.add_argument('--restart-empty', action='store_true',
                        help='Preserve and restart an interrupted attempt with no completed epoch/checkpoint.')
    parser.add_argument('--preflight', action='store_true', help='Synthetic CUDA steps only, no EEG.')
    args = parser.parse_args(argv)
    args.profile = default_profile  # No CLI escape to another partition.
    if not args.manual_run:
        raise ValueError('Add --manual-run to explicitly start one command. Nothing starts automatically.')
    if args.profile not in ('screen', 'full'):
        raise ValueError('Only screen or full development profiles are allowed.')
    if args.seed not in config['profiles'][args.profile]['seeds']:
        raise ValueError('Seed is not registered for this profile.')
    if require_finalist != (args.profile == 'full'):
        raise ValueError('Full repeats must pass the finalist gate.')
    prepared = load_prepared()
    selection_sha = None
    if require_finalist:
        selection, selection_sha = selected_finalists(digest(OUTPUT_ROOT / 'prepared.json'))
        if args.experiment not in selection['selected_experiments']:
            raise ValueError('This experiment is not a frozen finalist.')
    with exclusive_gpu_run():
        env = environment()
        if args.preflight:
            synthetic_preflight(args, config, config['experiments'][args.experiment], env)
        else:
            result = run(args, config, prepared, env, selection_sha)
            print(json.dumps(dict(experiment=args.experiment, seed=args.seed,
                                  profile=args.profile, status=result['status'],
                                  best_validation_metrics=result['best_validation_metrics'])), flush=True)
