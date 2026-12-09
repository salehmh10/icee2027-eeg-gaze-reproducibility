"""Explicit in-place CNN continuation: total ceiling 500, patience 10.

Keep the existing run directory and epoch history, continuing its full optimizer
and random state. Epoch51 replaces last.pt; no separate epoch50 checkpoint is
created. This changed training protocol is excluded from paper50 summaries.
"""
from contextlib import ExitStack, contextmanager
import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('part_a_for_epoch_extension', ROOT/'scripts/a_04_train_development.py')
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)
torch, np = runner.torch, runner.np
SCRIPT = 'scripts/a_04_continue_cnn.py'
MODE = 'extended_epochs'
BINDING_KEYS = ('model', 'seed', 'mode', 'batch_size', 'precision', 'train_count',
                'validation_count', 'validation_sha256', 'archive_sha256',
                'code_and_protocol_sha256', 'max_epochs', 'train_shuffle',
                'early_stopping_patience', 'environment')


def current_environment():
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0),
                cpu_threads=4)


def verify_sources(directory, recorded, *, extended):
    expected = runner.source_hashes()
    if extended:
        expected[SCRIPT] = runner.digest(ROOT/SCRIPT)
    if recorded != expected:
        raise ValueError('Parent source/config hashes differ from current code; continuation is unsafe')
    for name, value in expected.items():
        snapshot = directory/'source_snapshot'/name
        if not snapshot.is_file() or runner.digest(snapshot) != value:
            raise ValueError(f'Parent source snapshot is missing or changed: {name}')
    return expected


def process_is_running(pid):
    """Read-only liveness check; uncertain/access-denied processes count as live."""
    if not isinstance(pid, int) or pid <= 0:
        return True
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: no such PID.
        try:
            code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    if Path('/proc').is_dir():
        return Path(f'/proc/{pid}').exists()
    return True


def append_continuation_snapshot(directory, hashes):
    """Append only this helper; never rewrite the original nine source copies."""
    payload = (ROOT/SCRIPT).read_bytes()
    if runner.hashlib.sha256(payload).hexdigest() != hashes[SCRIPT]:
        raise ValueError('Continuation helper changed during setup')
    path = directory/'source_snapshot'/SCRIPT
    if path.exists():
        if runner.digest(path) != hashes[SCRIPT]:
            raise ValueError('Continuation source snapshot differs')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(payload)


@contextmanager
def continuation_lock(directory):
    """OS-held exclusive lock; process exit releases it even after a hard crash."""
    path = Path(directory)/'.continuation.lock'
    with path.open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Another continuation holds this run lock; no second training was started') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def inspect_parent(path, total_epochs, *, environment, patience=10):
    """Validate immutable lineage and state before the data loader is called."""
    path = Path(path).resolve()
    if path.name != 'last.pt':
        raise ValueError('Select the full-state last.pt checkpoint, not model-only weights')
    directory = path.parent
    record = json.loads((directory/'run.json').read_text(encoding='utf-8'))
    mode = record.get('mode')
    if mode not in ('registered', MODE):
        raise ValueError('Only a registered A run or this epoch-extension experiment can continue')
    model, seed = record.get('model'), record.get('seed')
    if model not in runner.CNN_NAMES or seed not in runner.SEEDS:
        raise ValueError('Parent model/seed is outside the registered CNN protocol')
    base = ROOT/'artifacts/part_a_development/runs'
    expected_parent = (base/model/f'seed_{seed}').resolve()
    if directory.parent != expected_parent:
        raise ValueError('Parent checkpoint path does not match its model/seed and experiment')
    if record.get('status') == 'running':
        if process_is_running(record.get('process_id')):
            raise ValueError('Parent process is still running or cannot be verified stopped')
    elif record.get('status') not in ('completed', 'interrupted', 'failed'):
        raise ValueError('Parent is not a stopped run; do not branch a running process')
    if record.get('test_evaluated') is not False or record.get('test_arrays_accessed') is not False:
        raise ValueError('Parent violates the sealed-test development policy')
    for key, expected in {'batch_size': 64, 'precision': 'float32', 'train_shuffle': True,
                          'early_stopping_patience': 20 if mode == 'registered' else patience,
                          'checkpoint_for_report': 'last'}.items():
        if record.get(key) != expected:
            raise ValueError(f'Parent training protocol changed: {key}')
    if record.get('environment') != environment:
        raise ValueError('Parent environment differs; exact continuation requires the same environment')
    verify_sources(directory, record['code_and_protocol_sha256'], extended=mode == MODE)
    if runner.digest(ROOT/'artifacts/a0_20261022/validation.json') != record['validation_sha256']:
        raise ValueError('Current data/split validation hash differs from the parent')
    if total_epochs != 500 or patience != 10:
        raise ValueError('This continuation uses the user-selected total ceiling500 and patience10')
    keys = (*BINDING_KEYS, 'continuation') if mode == MODE else BINDING_KEYS
    expected_binding = {key: record[key] for key in keys}
    checkpoint_hash = runner.digest(path)
    # The first continuation epoch has not committed yet if the current file
    # still has the original binding and exact original SHA. This is the only
    # accepted fallback; no duplicate epoch50 checkpoint is needed.
    raw = torch.load(path, map_location='cpu', weights_only=True)
    pending_transition = False
    if mode == MODE and raw.get('binding') != expected_binding:
        transition = record['continuation']
        old_binding = transition['original_binding']
        old_expected = {key: record[key] for key in BINDING_KEYS}
        old_expected.update(mode='registered', max_epochs=50, early_stopping_patience=20,
                            code_and_protocol_sha256=runner.source_hashes())
        if (old_binding != old_expected or checkpoint_hash != transition['original_checkpoint_sha256']
                or raw.get('epoch') != transition['boundary_epoch']
                or raw.get('binding') != old_binding):
            raise ValueError('Pending continuation checkpoint binding/hash/boundary was changed')
        checkpoint = runner.read_checkpoint(path, old_binding, allow_finished=True)
        pending_transition = True
    else:
        checkpoint = runner.read_checkpoint(path, expected_binding, allow_finished=True)
    if record['status'] == 'completed' and record.get('checkpoint_sha256') != checkpoint_hash:
        raise ValueError('Completed parent checkpoint SHA256 differs from its run record')
    if checkpoint.get('model_name') != model or checkpoint.get('seed') != seed:
        raise ValueError('Checkpoint model/seed disagrees with its binding')
    checkpoint_hashes = runner.source_hashes() if pending_transition else record['code_and_protocol_sha256']
    if checkpoint.get('code_and_protocol_sha256') != checkpoint_hashes:
        raise ValueError('Checkpoint source hashes disagree with its binding')
    if record.get('history') != checkpoint['history']:
        # An atomic checkpoint can commit just before its JSON report. Recover
        # only the immediate complete successor with an identical history prefix.
        if (record['status'] == 'completed' or len(record.get('history', [])) + 1 != checkpoint['epoch']
                or record.get('history') != checkpoint['history'][:-1]):
            raise ValueError('Parent report and checkpoint history disagree')
    elif record.get('last_complete_epoch') != checkpoint['epoch']:
        raise ValueError('Parent report and checkpoint epoch disagree')
    if checkpoint['epoch'] > record['max_epochs']:
        raise ValueError('Parent checkpoint exceeds its declared epoch ceiling')
    if mode == 'registered' and record['max_epochs'] != 50:
        raise ValueError('Part A parent must use the fixed 50-epoch protocol')
    recover_finished = (mode == MODE and not pending_transition and checkpoint['training_finished']
                        and record['status'] != 'completed')
    if not checkpoint['epoch'] < total_epochs and not recover_finished:
        raise ValueError('The total max_epochs ceiling was already reached')
    if total_epochs < record['max_epochs']:
        raise ValueError('An extension cannot shorten the parent epoch ceiling')
    if (checkpoint['stale_epochs'] >= patience or record.get('stopped_early', False)) and not recover_finished:
        raise ValueError('Parent already reached early stopping; extending would reset the stopping rule')
    parent_ceiling = 50 if pending_transition else record['max_epochs']
    if (checkpoint['training_finished'] and checkpoint['epoch'] != parent_ceiling
            and not (recover_finished and checkpoint['stale_epochs'] >= patience)):
        raise ValueError('Only a completed epoch-budget stop can be extended')
    if record['status'] == 'completed' and not checkpoint['training_finished']:
        raise ValueError('Completed parent has an unfinished checkpoint')
    best, stale = float('inf'), 0
    for entry in checkpoint['history']:
        value = entry['validation_metrics']['mse_px2']
        if not math.isfinite(value):
            raise ValueError('Parent validation history is nonfinite')
        if value < best:
            best, stale = value, 0
        else:
            stale += 1
    if best != checkpoint['best_validation_mse'] or stale != checkpoint['stale_epochs']:
        raise ValueError('Checkpoint early-stopping state does not match its validation history')
    return record, checkpoint, dict(path=str(path), sha256=checkpoint_hash,
                                   last_complete_epoch=checkpoint['epoch'], mode=mode,
                                   pending_transition=pending_transition,
                                   recover_finished=recover_finished)


def verify_loaded_data(parent, train, validation):
    if (len(train) != parent['train_count'] or len(validation) != parent['validation_count']
            or train.archive_sha256 != parent['archive_sha256']
            or validation.archive_sha256 != parent['archive_sha256']):
        raise ValueError('Loaded training/validation data differ from the checkpoint binding')


def make_record(parent, checkpoint, lineage, total_epochs, preflight, patience=10):
    hashes = runner.source_hashes()
    hashes[SCRIPT] = runner.digest(ROOT/SCRIPT)
    transition = (copy.deepcopy(parent['continuation']) if parent['mode'] == MODE else
                  dict(experiment='user_selected_in_place_continuation',
                       original_binding=copy.deepcopy(checkpoint['binding']),
                       original_checkpoint_sha256=lineage['sha256'], boundary_epoch=checkpoint['epoch'],
                       total_max_epochs=total_epochs, early_stopping_patience=patience,
                       preserved='model, seed, data, optimizer, RNG, shuffle, best/stale state',
                       eligible_for_part_a_summary=False, separate_boundary_checkpoint=False))
    record = {key: copy.deepcopy(parent[key]) for key in BINDING_KEYS}
    record.update(mode=MODE, max_epochs=total_epochs, code_and_protocol_sha256=hashes,
                  continuation=transition, early_stopping_patience=patience,
                  status='ready', manual_run=True,
                  process_id=os.getpid(), preflight=preflight, history=[],
                  test_evaluated=False, test_arrays_accessed=False,
                  checkpoint_for_report='last', checkpoint_version=runner.CHECKPOINT_VERSION,
                  resume_scope='next_epoch; same_bound_environment; full_RNG_and_early_stop_retained')
    binding = {key: record[key] for key in (*BINDING_KEYS, 'continuation')}
    return record, binding


def format_epoch_progress(record):
    """Display coordinate RMSE; take the root after pooling squared errors."""
    entry = record['history'][-1]
    metrics = entry['validation_metrics']
    pixels_per_mm = metrics['pixels_per_mm']
    train_rmse_mm = math.sqrt(entry['train_mse_px2']) / pixels_per_mm
    best_rmse_mm = math.sqrt(record['best_validation_mse']) / pixels_per_mm
    previous_seconds = record['history'][-2]['seconds'] if len(record['history']) > 1 else 0.0
    return (
        f"Epoch {entry['epoch']:03d}/{record['max_epochs']} | "
        f"Train RMSE: {train_rmse_mm:.2f} mm | "
        f"Val RMSE: {metrics['coordinate_rmse_mm']:.2f} mm | "
        f"Best Val RMSE: {best_rmse_mm:.2f} mm | "
        f"No improvement: {record['stale_epochs']}/{record['early_stopping_patience']} | "
        f"Epoch time: {entry['seconds'] - previous_seconds:.1f}s"
    )


def run_extension_epochs(**kwargs):
    """Keep training/checkpoints unchanged and show RMSE in millimetres."""
    record = kwargs['record']
    original_print = getattr(runner, 'print', print)

    def print_metrics(message, **options):
        value = json.loads(message)
        if 'epoch' in value:
            original_print(format_epoch_progress(record), **options)
        else:
            original_print(message, **options)

    original_print('Progress metric: coordinate RMSE in mm (pooled X/Y squared error).', flush=True)
    runner.print = print_metrics
    try:
        return runner.run_epochs(**kwargs)
    finally:
        runner.print = original_print


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-checkpoint', type=Path, required=True,
                        help='The existing run full-state last.pt; updated in the same folder')
    parser.add_argument('--max-epochs', type=int, choices=(500,), default=500,
                        help='Total ceiling including the completed50:500')
    parser.add_argument('--patience', type=int, choices=(10,), default=10,
                        help='Stop after10 consecutive epochs without a strict validation MSE improvement')
    parser.add_argument('--manual-run', action='store_true',
                        help='Required explicit user launch; no automatic training')
    return parser


def execute(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this CNN continuation')
    parent, checkpoint, lineage = inspect_parent(args.from_checkpoint, args.max_epochs,
                                                 environment=current_environment(), patience=args.patience)
    if lineage['recover_finished']:
        destination = args.from_checkpoint.resolve().parent
        runner.finalize_checkpoint_record(parent, checkpoint, destination)
        print(json.dumps(dict(output=str(destination), status='completed', mode=MODE,
                              recovered_report=True, training_started=False)), flush=True)
        return
    preflight = runner.check_preflight(parent['model'], False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    archive = ROOT.parent/'EEGEYENET DATA/Position_task_with_dots_synchronised_min.npz'
    artifacts = ROOT/'artifacts/a0_20261022'
    with ExitStack() as stack:
        train = runner.load_development_split(archive, artifacts, 'train')
        stack.callback(train.close)
        validation = runner.load_development_split(archive, artifacts, 'validation')
        stack.callback(validation.close)
        verify_loaded_data(parent, train, validation)
        seed = parent['seed']
        generators = {'train': torch.Generator().manual_seed(seed),
                      'validation': torch.Generator().manual_seed(seed+1)}
        train_loader = torch.utils.data.DataLoader(train, batch_size=64, shuffle=True,
                                                   num_workers=0, generator=generators['train'])
        val_loader = torch.utils.data.DataLoader(validation, batch_size=64, shuffle=False,
                                                 num_workers=0, generator=generators['validation'])
        model = runner.build_cnn(parent['model']).to(torch.device('cuda'))
        optimizer = runner.KerasAdam(model.parameters())
        record, binding = make_record(parent, checkpoint, lineage, args.max_epochs, preflight, args.patience)
        destination = args.from_checkpoint.resolve().parent
        verify_sources(destination, parent['code_and_protocol_sha256'], extended=parent['mode'] == MODE)
        append_continuation_snapshot(destination, record['code_and_protocol_sha256'])
        run_extension_epochs(model=model, optimizer=optimizer, scheduler=None,
                             train_loader=train_loader, val_loader=val_loader,
                             subjects=validation.subject_ids, device=torch.device('cuda'),
                             record=record, destination=destination, binding=binding,
                             generators=generators, resumed=checkpoint)
    print(json.dumps(dict(output=str(destination), status=record['status'], mode=MODE)), flush=True)


def main(argv=None):
    args = make_parser().parse_args(argv)
    if not args.manual_run:
        raise RuntimeError('This optional experiment requires --manual-run; no training was started')
    if args.from_checkpoint.name != 'last.pt' or not args.from_checkpoint.is_file():
        raise ValueError('Select the existing full-state last.pt checkpoint')
    with continuation_lock(args.from_checkpoint.resolve().parent):
        execute(args)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted. The same last.pt holds the last complete epoch; no next model starts.', flush=True)
        raise SystemExit(130)
