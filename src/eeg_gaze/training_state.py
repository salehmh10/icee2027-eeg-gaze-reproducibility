"""Atomic epoch-boundary checkpoints and explicit random-state restoration.

Checkpoints contain tensors and primitive containers only, so loading uses
PyTorch's restricted ``weights_only=True`` path. They cannot resume mid-epoch:
an interrupted epoch is deliberately replayed from the last complete epoch.
"""
from __future__ import annotations

import os
from pathlib import Path
import random

import numpy as np
import torch

CHECKPOINT_VERSION = 2


def capture_rng(generators):
    numpy_state = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': {'name': numpy_state[0],
                  'keys': torch.from_numpy(numpy_state[1].astype(np.int64)),
                  'position': int(numpy_state[2]),
                  'has_gauss': int(numpy_state[3]),
                  'cached_gaussian': float(numpy_state[4])},
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
        'loader_generators': {key: value.get_state() for key, value in generators.items()},
    }


def restore_rng(state, generators):
    if set(state['loader_generators']) != set(generators):
        raise ValueError('Checkpoint data-loader generator registry differs')
    random.setstate(state['python'])
    value = state['numpy']
    np.random.set_state((value['name'], value['keys'].cpu().numpy().astype(np.uint32),
                         value['position'], value['has_gauss'], value['cached_gaussian']))
    torch.set_rng_state(state['torch_cpu'].cpu())
    if state['torch_cuda']:
        if not torch.cuda.is_available() or len(state['torch_cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA device count differs from the checkpoint')
        torch.cuda.set_rng_state_all([value.cpu() for value in state['torch_cuda']])
    for key, value in generators.items():
        value.set_state(state['loader_generators'][key].cpu())


def atomic_torch_save(value, path):
    """Never replace the last complete checkpoint with an incomplete write."""
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_checkpoint(path, expected_binding, *, allow_finished=False):
    """Reject legacy/incompatible files before their state reaches a model."""
    value = torch.load(Path(path), map_location='cpu', weights_only=True)
    if not isinstance(value, dict) or value.get('checkpoint_version') != CHECKPOINT_VERSION:
        raise ValueError('This legacy checkpoint lacks complete RNG/resume state. '
                         'Start a fresh run without --resume; the old checkpoint is preserved.')
    required = {'binding', 'model', 'optimizer', 'scheduler', 'epoch', 'rng',
                'best_validation_mse', 'stale_epochs', 'history', 'elapsed_seconds',
                'training_finished', 'test_evaluated', 'test_arrays_accessed'}
    if not required <= value.keys():
        raise ValueError('Checkpoint is incomplete; exact epoch-boundary resume is unavailable')
    if value['binding'] != expected_binding:
        differing = sorted(key for key in set(value['binding']) | set(expected_binding)
                           if value['binding'].get(key) != expected_binding.get(key))
        raise ValueError('Resume binding changed (model/data/split/code/config/environment): '
                         + ', '.join(differing))
    if value['test_evaluated'] is not False or value['test_arrays_accessed'] is not False:
        raise ValueError('Checkpoint violates sealed-test development policy')
    epoch, history = value['epoch'], value['history']
    if not isinstance(epoch, int) or epoch < 1 or len(history) != epoch:
        raise ValueError('Checkpoint epoch and complete history disagree')
    if [entry['epoch'] for entry in history] != list(range(1, epoch + 1)):
        raise ValueError('Checkpoint epoch history is not consecutive')
    rng = value['rng']
    if not isinstance(rng, dict) or set(rng) != {
            'python', 'numpy', 'torch_cpu', 'torch_cuda', 'loader_generators'}:
        raise ValueError('Checkpoint lacks complete random-state metadata')
    if value['training_finished'] and not allow_finished:
        raise ValueError('This run already reached its stopping rule; it cannot be extended')
    return value


def restore_checkpoint(value, model, optimizer, scheduler, generators):
    if (value['scheduler'] is None) != (scheduler is None):
        raise ValueError('Checkpoint scheduler differs from the current model')
    model.load_state_dict(value['model'], strict=True)
    optimizer.load_state_dict(value['optimizer'])
    if scheduler is not None:
        scheduler.load_state_dict(value['scheduler'])
    # Restore after construction/loading, which can consume initialization RNG.
    restore_rng(value['rng'], generators)
