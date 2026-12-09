"""Manually run one remaining CNN architecture and independent seed with total500/patience10 on CUDA.

Only train/validation are loaded. Each invocation runs exactly one model/seed, and
--resume continues its own full-state last.pt in the same directory. The frozen
paper runner and continuation helper retain their source hashes.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = 'scripts/a_04_train_baseline_500.py'
CONTINUATION_SCRIPT = 'scripts/a_04_continue_cnn.py'
_spec = importlib.util.spec_from_file_location('baseline500_frozen_continuation', ROOT/CONTINUATION_SCRIPT)
continuation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(continuation)
runner, torch, np = continuation.runner, continuation.torch, continuation.np
MODE = 'cnn_baseline_500_10'
MODEL_NAMES = ('pyramidal_cnn', 'eegnet', 'inception_time', 'xception')
SEEDS = (11, 22, 33, 44, 55)


def source_hashes():
    return {**runner.source_hashes(),
            CONTINUATION_SCRIPT: runner.digest(ROOT/CONTINUATION_SCRIPT),
            SCRIPT: runner.digest(ROOT/SCRIPT)}


def binding_for(record):
    return {key: record[key] for key in continuation.BINDING_KEYS}


def seed_directory(model_name, seed):
    return ROOT/f'artifacts/part_a_development/runs/{model_name}/seed_{seed}'


def refuse_active_training(*, except_directory=None):
    """Read existing neural run metadata before starting another GPU fit."""
    base = ROOT/'artifacts/part_a_development/runs'
    for model_name in runner.CNN_NAMES:
        for report in (base/model_name).glob('seed_*/*/run.json'):
            if except_directory is not None and report.parent.resolve() == except_directory.resolve():
                continue
            record = json.loads(report.read_text(encoding='utf-8'))
            if record.get('status') in ('preparing', 'ready', 'running'):
                if continuation.process_is_running(record.get('process_id')):
                    raise ValueError(f'Another neural training process is still active: {report.parent}')


def refuse_duplicate(model_name, seed, *, except_directory=None):
    """Called under a seed-wide OS lock, including on explicit resume."""
    for directory in seed_directory(model_name, seed).glob('*'):
        if not directory.is_dir() or directory == except_directory:
            continue
        report = directory/'run.json'
        if not report.exists():
            continue
        record = json.loads(report.read_text(encoding='utf-8'))
        if record.get('mode') not in (MODE, continuation.MODE):
            continue
        if record.get('status') in ('preparing', 'ready', 'running'):
            if continuation.process_is_running(record.get('process_id')):
                raise ValueError(f'Another run for {model_name}/seed{seed} is still active: {directory}')
        if record.get('status') == 'completed':
            raise ValueError(f'{model_name}/seed{seed} already has a completed run: {directory}')
        if (directory/'last.pt').exists():
            raise ValueError(f'{model_name}/seed{seed} has a partial run; use --resume "{directory / "last.pt"}"')
        # A stopped attempt before epoch1 has no resumable state. Preserve its
        # record and allow a new independently initialized attempt.


def verify_sources(directory, recorded):
    expected = source_hashes()
    if recorded != expected:
        raise ValueError('Source/config hashes differ; resuming this run is unsafe')
    for relative, expected_hash in expected.items():
        snapshot = directory/'source_snapshot'/relative
        if not snapshot.is_file() or runner.digest(snapshot) != expected_hash:
            raise ValueError(f'Source snapshot is missing or changed: {relative}')


def inspect_resume(path, model_name, seed, environment):
    path = Path(path).resolve()
    directory = path.parent
    if path.name != 'last.pt' or not path.is_file():
        raise ValueError('Select this seed full-state last.pt checkpoint')
    if directory.parent != seed_directory(model_name, seed).resolve():
        raise ValueError('Checkpoint path belongs to a different model/seed')
    record = json.loads((directory/'run.json').read_text(encoding='utf-8'))
    expected = dict(model=model_name, seed=seed, mode=MODE, batch_size=64,
                    precision='float32', max_epochs=500, early_stopping_patience=10,
                    train_shuffle=True, checkpoint_for_report='last',
                    test_evaluated=False, test_arrays_accessed=False)
    for key, value in expected.items():
        if record.get(key) != value or (value is False and record.get(key) is not False):
            raise ValueError(f'Resume model/seed/protocol differs: {key}')
    if record.get('status') == 'running':
        if continuation.process_is_running(record.get('process_id')):
            raise ValueError('Run process is still active or cannot be verified stopped')
    elif record.get('status') not in ('interrupted', 'failed', 'completed'):
        raise ValueError('Checkpoint does not belong to a stopped training run')
    if record.get('environment') != environment:
        raise ValueError('Resume environment differs from the original run')
    verify_sources(directory, record['code_and_protocol_sha256'])
    if runner.digest(ROOT/'artifacts/a0_20261022/validation.json') != record['validation_sha256']:
        raise ValueError('Current data/split validation hash differs from the run')
    checkpoint = runner.read_checkpoint(path, binding_for(record), allow_finished=True)
    if (checkpoint.get('model_name') != model_name or checkpoint.get('seed') != seed
            or checkpoint.get('code_and_protocol_sha256') != record['code_and_protocol_sha256']):
        raise ValueError('Checkpoint model/seed/source metadata disagree with its binding')
    if record['status'] == 'completed':
        if record.get('checkpoint_sha256') != runner.digest(path):
            raise ValueError('Completed checkpoint SHA differs from its report')
        raise ValueError('This run is already completed; its stopping rule cannot be reset')
    history = record.get('history', [])
    if history != checkpoint['history']:
        if (len(history)+1 != checkpoint['epoch'] or history != checkpoint['history'][:-1]
                or record.get('last_complete_epoch') != len(history)):
            raise ValueError('Report/checkpoint history disagree beyond one atomic commit')
    elif record.get('last_complete_epoch') != checkpoint['epoch']:
        raise ValueError('Report/checkpoint epoch disagree')
    best, stale = float('inf'), 0
    for entry in checkpoint['history']:
        value = entry['validation_metrics']['mse_px2']
        if not math.isfinite(value):
            raise ValueError('Nonfinite validation history')
        if value < best:
            best, stale = value, 0
        else:
            stale += 1
    if best != checkpoint['best_validation_mse'] or stale != checkpoint['stale_epochs']:
        raise ValueError('Checkpoint stopping state disagrees with its history')
    if checkpoint['epoch'] > 500 or stale > 10:
        raise ValueError('Checkpoint passed its stopping rule')
    finished = checkpoint['epoch'] == 500 or stale == 10
    if checkpoint['training_finished'] is not finished:
        raise ValueError('Checkpoint finished flag disagrees with its stopping rule')
    return record, checkpoint


def initialize_seed(seed):
    runner.random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def new_record(model_name, seed, environment, hashes, preflight):
    return dict(model=model_name, seed=seed, mode=MODE, status='preparing',
                initialization='independent_random_seed', manual_run=True,
                process_id=os.getpid(), preflight=preflight,
                batch_size=64, precision='float32', train_shuffle=True,
                max_epochs=500, early_stopping_patience=10,
                checkpoint_for_report='last', checkpoint_version=runner.CHECKPOINT_VERSION,
                eligible_for_paper_50_epoch_summary=False,
                test_evaluated=False, test_arrays_accessed=False,
                validation_sha256=runner.digest(ROOT/'artifacts/a0_20261022/validation.json'),
                code_and_protocol_sha256=hashes, environment=environment,
                resume_scope='same_run_next_epoch; full_optimizer_RNG_and_stopping_state',
                history=[], last_complete_epoch=0)


def execute(args):
    if not args.resume:
        refuse_active_training()
    environment = continuation.current_environment()
    checkpoint = None
    if args.resume:
        destination = args.resume.resolve().parent
        record, checkpoint = inspect_resume(args.resume, args.model, args.seed, environment)
        refuse_duplicate(args.model, args.seed, except_directory=destination)
        if checkpoint['training_finished']:
            runner.finalize_checkpoint_record(record, checkpoint, destination)
            print(json.dumps(dict(output=str(destination), status='completed', mode=MODE,
                                  recovered_report=True, training_started=False)), flush=True)
            return
        refuse_active_training(except_directory=destination)
        record['process_id'] = os.getpid()
    else:
        refuse_duplicate(args.model, args.seed)
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        destination = seed_directory(args.model, args.seed)/f'{MODE}_{timestamp}'
        record = new_record(args.model, args.seed, environment, source_hashes(),
                            runner.check_preflight(args.model, False))
        destination.mkdir(exist_ok=False)
        runner.snapshot_sources(destination, record['code_and_protocol_sha256'])
        runner.write_json(destination/'run.json', record)
    print(f'Run directory: {destination.resolve()}', flush=True)
    print(f'Resume checkpoint after the first complete epoch: {destination / "last.pt"}', flush=True)
    try:
        if checkpoint:
            record['preflight'] = runner.check_preflight(args.model, False)
        initialize_seed(args.seed)
        archive = ROOT.parent/'EEGEYENET DATA/Position_task_with_dots_synchronised_min.npz'
        artifacts = ROOT/'artifacts/a0_20261022'
        with ExitStack() as stack:
            train = runner.load_development_split(archive, artifacts, 'train')
            stack.callback(train.close)
            validation = runner.load_development_split(archive, artifacts, 'validation')
            stack.callback(validation.close)
            if checkpoint:
                continuation.verify_loaded_data(record, train, validation)
            else:
                if train.archive_sha256 != validation.archive_sha256:
                    raise ValueError('Train and validation came from different archives')
                record.update(train_count=len(train), validation_count=len(validation),
                              archive_sha256=train.archive_sha256)
            verify_sources(destination, record['code_and_protocol_sha256'])
            if runner.digest(artifacts/'validation.json') != record['validation_sha256']:
                raise ValueError('Data/split validation changed during setup')
            generators = {'train': torch.Generator().manual_seed(args.seed),
                          'validation': torch.Generator().manual_seed(args.seed+1)}
            train_loader = torch.utils.data.DataLoader(train, batch_size=64, shuffle=True,
                                                       num_workers=0, generator=generators['train'])
            val_loader = torch.utils.data.DataLoader(validation, batch_size=64, shuffle=False,
                                                     num_workers=0, generator=generators['validation'])
            model = runner.build_cnn(args.model).to(torch.device('cuda'))
            optimizer = runner.KerasAdam(model.parameters())
            continuation.run_extension_epochs(
                model=model, optimizer=optimizer, scheduler=None,
                train_loader=train_loader, val_loader=val_loader, subjects=validation.subject_ids,
                device=torch.device('cuda'), record=record, destination=destination,
                binding=binding_for(record), generators=generators, resumed=checkpoint)
    except BaseException as exc:
        if record.get('status') not in ('interrupted', 'failed', 'completed'):
            record.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                          error=f'{type(exc).__name__}: {exc}')
            runner.write_json(destination/'run.json', record)
        raise
    print(json.dumps(dict(output=str(destination), status=record['status'], mode=MODE)), flush=True)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODEL_NAMES, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--resume', type=Path, help='Resume this seed last.pt in the same run folder')
    parser.add_argument('--manual-run', action='store_true', help='Required explicit single-run launch')
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    if not args.manual_run:
        raise RuntimeError('Use --manual-run to launch one model/seed explicitly; training remains paused')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this CNN training')
    if args.resume and (args.resume.name != 'last.pt' or not args.resume.is_file()):
        raise ValueError('Select an existing full-state last.pt for --resume')
    parent = seed_directory(args.model, args.seed)
    parent.mkdir(parents=True, exist_ok=True)
    # The parent lock also covers fresh-directory allocation, preventing two
    # simultaneous commands for one model/seed from both passing duplicate checks.
    with continuation.continuation_lock(parent):
        if args.resume:
            with continuation.continuation_lock(args.resume.resolve().parent):
                execute(args)
        else:
            execute(args)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted. Resume last.pt after the last complete epoch; no next model or seed starts.', flush=True)
        raise SystemExit(130)
