"""Part A: one explicitly selected CNN and seed, train/validation only.

There is no test loader, batch override, AMP switch, or automatic next model.
Ctrl+C preserves the last complete epoch; --resume requires its full RNG state.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import torch
from eeg_gaze.development_data import load_development_split
from eeg_gaze.regression_metrics import regression_metrics
from eeg_gaze.paper_cnns import MODEL_NAMES as CNN_NAMES, build_cnn
from eeg_gaze.keras_adam import KerasAdam
from eeg_gaze.preflight_contract import validate_preflight
from eeg_gaze.training_state import (CHECKPOINT_VERSION, atomic_torch_save, capture_rng,
                                     read_checkpoint, restore_checkpoint)

SEEDS = (11, 22, 33, 44, 55)
SOURCE_FILES = ('scripts/a_04_train_development.py', 'src/eeg_gaze/paper_cnns.py',
                'src/eeg_gaze/keras_adam.py',
                'src/eeg_gaze/development_data.py', 'src/eeg_gaze/regression_metrics.py',
                'src/eeg_gaze/training_state.py', 'src/eeg_gaze/preflight_contract.py',
                'configs/part_a_protocol.json',
                'configs/part_a_cnn_models.json')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def source_hashes():
    return {name: digest(ROOT/name) for name in SOURCE_FILES}


def snapshot_sources(destination, hashes):
    for relative, expected_hash in hashes.items():
        payload = (ROOT/relative).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected_hash:
            raise RuntimeError('Source changed during run setup')
        snapshot = destination/'source_snapshot'/relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(payload)


def check_preflight(model_name, allow_shared_gpu_memory):
    path = ROOT/f'artifacts/part_a_development/preflight/{model_name}.json'
    if not path.exists():
        raise RuntimeError(f'Run the synthetic part-3 preflight for {model_name} first')
    check = json.loads(path.read_text(encoding='utf-8'))
    validate_preflight(check, ROOT, model_name, gpu=torch.cuda.get_device_name(0),
                       torch_version=str(torch.__version__),
                       vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                       allow_shared_gpu_memory=allow_shared_gpu_memory)
    return {'path': str(path), 'sha256': digest(path), 'shared_memory_allowed': allow_shared_gpu_memory}


def evaluate(model, loader, device, limit=None):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for batch, (inputs, expected) in enumerate(loader):
            if limit is not None and batch >= limit:
                break
            result = model(inputs.unsqueeze(1).to(device))
            if result.shape != expected.shape or not torch.isfinite(result).all():
                raise ValueError('Invalid validation predictions')
            predictions.append(result.cpu().numpy())
            targets.append(expected.numpy())
    if not predictions:
        raise ValueError('Validation loader is empty')
    return np.concatenate(predictions), np.concatenate(targets)


def run_epochs(*, model, optimizer, scheduler, train_loader, val_loader, subjects,
               device, record, destination, binding, generators, resumed=None):
    """Training control flow, also exercised with tiny synthetic CPU tests."""
    if record['model'] not in CNN_NAMES:
        raise ValueError('Only the five registered CNN models are enabled')
    smoke = record['mode'] == 'smoke'
    maximum = 1 if smoke else record['max_epochs']
    best = resumed['best_validation_mse'] if resumed else float('inf')
    stale = resumed['stale_epochs'] if resumed else 0
    previous_seconds = resumed['elapsed_seconds'] if resumed else 0.0
    completed_epoch = resumed['epoch'] if resumed else 0
    if resumed:
        restore_checkpoint(resumed, model, optimizer, scheduler, generators)
        record['history'] = list(resumed['history'])
    record['last_complete_epoch'] = completed_epoch
    record['status'] = 'running'
    write_json(destination/'run.json', record)
    start = time.perf_counter()
    committed_history = list(record['history'])
    try:
        for epoch in range(completed_epoch + 1, maximum + 1):
            model.train()
            total_loss, count = 0.0, 0
            lr = optimizer.param_groups[0]['lr']
            for batch, (inputs, targets) in enumerate(train_loader):
                if smoke and batch >= 2:
                    break
                inputs, targets = inputs.unsqueeze(1).to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(inputs)
                if outputs.shape != targets.shape:
                    raise ValueError('Training prediction shape differs from XY targets')
                loss = torch.nn.functional.mse_loss(outputs, targets)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                optimizer.step()
                model.apply_constraints()
                total_loss += float(loss.detach())*len(targets)
                count += len(targets)
            if count == 0:
                raise ValueError('Training loader is empty')
            predicted, actual = evaluate(model, val_loader, device, 1 if smoke else None)
            metrics = regression_metrics(predicted, actual, subject_ids=subjects[:len(actual)])
            value = float(np.mean((predicted.astype(np.float64)-actual)**2))
            if not np.isfinite(value):
                raise ValueError('Nonfinite validation loss')
            if scheduler is not None:
                scheduler.step()
            if value < best:
                best, stale = value, 0
            else:
                stale += 1
            early_stop = stale >= record['early_stopping_patience']
            elapsed = previous_seconds + time.perf_counter()-start
            entry = dict(epoch=epoch, lr=lr, train_mse_px2=total_loss/count,
                         validation_metrics=metrics, seconds=elapsed,
                         training_samples_seen=count, validation_samples_seen=len(actual))
            next_history = [*committed_history, entry]
            checkpoint = dict(checkpoint_version=CHECKPOINT_VERSION, binding=binding,
                              model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                              scheduler=scheduler.state_dict() if scheduler else None,
                              model_name=record['model'], seed=record['seed'],
                              test_evaluated=False, test_arrays_accessed=False,
                              code_and_protocol_sha256=record['code_and_protocol_sha256'],
                              rng=capture_rng(generators), best_validation_mse=best,
                              stale_epochs=stale, history=next_history, elapsed_seconds=elapsed,
                              training_finished=bool(early_stop or epoch == maximum))
            # Only fully validated epochs become resumable. Never save partial weights.
            atomic_torch_save(checkpoint, destination/'last.pt')
            committed_history = next_history
            completed_epoch = epoch
            record.update(history=committed_history, last_complete_epoch=completed_epoch,
                          best_validation_mse=best, stale_epochs=stale)
            write_json(destination/'run.json', record)
            print(json.dumps(dict(model=record['model'], seed=record['seed'], epoch=epoch,
                                  validation_mse_px2=value, seconds=elapsed)), flush=True)
            if early_stop:
                record['stopped_early'] = True
                break
        record.update(status='completed', elapsed_seconds=previous_seconds+time.perf_counter()-start,
                      checkpoint_sha256=digest(destination/'last.pt'))
    except KeyboardInterrupt:
        record.update(status='interrupted', interruption='user_keyboard_interrupt',
                      history=committed_history, last_complete_epoch=completed_epoch,
                      elapsed_seconds=previous_seconds+time.perf_counter()-start)
        write_json(destination/'run.json', record)
        raise
    except BaseException as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}',
                      history=committed_history, last_complete_epoch=completed_epoch,
                      elapsed_seconds=previous_seconds+time.perf_counter()-start)
        write_json(destination/'run.json', record)
        raise
    write_json(destination/'run.json', record)
    return record


def finalize_checkpoint_record(record, checkpoint, destination):
    """Recover metadata after a final checkpoint committed but its report did not."""
    if not checkpoint['training_finished']:
        raise ValueError('Only a checkpoint at its stopping rule can be finalized')
    record.update(status='completed', history=checkpoint['history'],
                  last_complete_epoch=checkpoint['epoch'],
                  best_validation_mse=checkpoint['best_validation_mse'],
                  stale_epochs=checkpoint['stale_epochs'],
                  elapsed_seconds=checkpoint['elapsed_seconds'],
                  recovered_completed_checkpoint=True,
                  checkpoint_sha256=digest(destination/'last.pt'))
    if checkpoint['epoch'] < record['max_epochs']:
        record['stopped_early'] = True
    write_json(destination/'run.json', record)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=CNN_NAMES, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--smoke', action='store_true', help='Two training batches and one validation batch; diagnostic only')
    parser.add_argument('--resume', type=Path, help='Resume a current-format last.pt at the next complete epoch')
    parser.add_argument('--allow-shared-gpu-memory', action='store_true')
    parser.add_argument('--manual-run', action='store_true', help='Explicit user-started single run; leaves automatic queue paused')
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    if (ROOT/'artifacts/part_a_development/PAUSED_BY_USER.json').exists() and not args.manual_run:
        raise RuntimeError('Automatic training is paused. The user can start one run with --manual-run; the queue remains paused.')
    if args.smoke and args.resume:
        raise ValueError('Diagnostic smoke runs cannot resume or enter registered results')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for these registered runs')
    preflight = check_preflight(args.model, args.allow_shared_gpu_memory)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    hashes = source_hashes()
    archive = ROOT.parent/'EEGEYENET DATA/Position_task_with_dots_synchronised_min.npz'
    artifacts = ROOT/'artifacts/a0_20261022'
    with ExitStack() as stack:
        train = load_development_split(archive, artifacts, 'train')
        stack.callback(train.close)
        validation = load_development_split(archive, artifacts, 'validation')
        stack.callback(validation.close)
        generators = {'train': torch.Generator().manual_seed(args.seed),
                      'validation': torch.Generator().manual_seed(args.seed+1)}
        train_loader = torch.utils.data.DataLoader(train, batch_size=64, shuffle=True,
                                                   num_workers=0, generator=generators['train'])
        val_loader = torch.utils.data.DataLoader(validation, batch_size=64, shuffle=False,
                                                 num_workers=0, generator=generators['validation'])
        model = build_cnn(args.model)
        device = torch.device('cuda')
        model.to(device)
        optimizer = KerasAdam(model.parameters())
        scheduler = None
        now = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        mode = 'smoke' if args.smoke else 'registered'
        record = dict(model=args.model, seed=args.seed, mode=mode, status='ready',
                      manual_run=args.manual_run, process_id=os.getpid(),
                      preflight=preflight,
                      batch_size=64, precision='float32', train_count=len(train), validation_count=len(validation),
                      test_evaluated=False, test_arrays_accessed=False,
                      validation_sha256=digest(artifacts/'validation.json'),
                      archive_sha256=train.archive_sha256, code_and_protocol_sha256=hashes,
                      max_epochs=50, checkpoint_for_report='last',
                      train_shuffle=True, early_stopping_patience=20,
                      checkpoint_version=CHECKPOINT_VERSION,
                      resume_scope='next_epoch; interrupted_partial_epoch_replayed; same_bound_environment',
                      environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                                       numpy=np.__version__, cuda=torch.version.cuda,
                                       cudnn=torch.backends.cudnn.version(),
                                       gpu=torch.cuda.get_device_name(0), cpu_threads=4), history=[])
        binding = {key: record[key] for key in ('model', 'seed', 'mode', 'batch_size', 'precision',
                    'train_count', 'validation_count', 'validation_sha256', 'archive_sha256',
                    'code_and_protocol_sha256', 'max_epochs', 'train_shuffle',
                    'early_stopping_patience', 'environment')}
        resumed = read_checkpoint(args.resume, binding, allow_finished=True) if args.resume else None
        if resumed and resumed['epoch'] > record['max_epochs']:
            raise ValueError('Checkpoint exceeds the paper epoch limit')
        if resumed and resumed['training_finished']:
            parent_record = args.resume.with_name('run.json')
            if parent_record.exists() and json.loads(parent_record.read_text(encoding='utf-8')).get('status') == 'completed':
                raise ValueError('This run is already completed; no checkpoint recovery or further training is needed')
        destination = ROOT/f'artifacts/part_a_development/runs/{args.model}/seed_{args.seed}/{mode}_{now}'
        destination.mkdir(parents=True, exist_ok=False)
        if args.resume:
            record['resumed_from'] = {'path': str(args.resume.resolve()), 'sha256': digest(args.resume),
                                     'last_complete_epoch': resumed['epoch']}
            atomic_torch_save(resumed, destination/'last.pt')
        snapshot_sources(destination, hashes)
        if resumed and resumed['training_finished']:
            finalize_checkpoint_record(record, resumed, destination)
        else:
            run_epochs(model=model, optimizer=optimizer, scheduler=scheduler,
                       train_loader=train_loader, val_loader=val_loader, subjects=validation.subject_ids,
                       device=device, record=record, destination=destination,
                       binding=binding, generators=generators, resumed=resumed)
    print(json.dumps(dict(output=str(destination), status=record['status'], mode=mode)), flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted. Last complete epoch is preserved; no next model was started.', flush=True)
        raise SystemExit(130)
