"""Frozen TRAIN-only feature bank; no generated EEG or optimization."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .c_generator_control import atomic_json
from .c_generator_training import _read, _sha, _require, _signature, _utc
from .c_zuna_data import PreparedRole
from .c_zuna_sampling import NORMALIZATION
from .c_zuna_alignment_loss import native_features, moment_vector, AlignmentLoss


def random_seed(seed, stream, *coordinates):
    return int(np.random.SeedSequence([seed, stream, *coordinates]).generate_state(1)[0])


def subject_groups(subjects):
    labels = np.asarray(subjects)
    ids = np.unique(labels)
    if labels.ndim != 1 or labels.dtype.kind not in 'iu' or np.any(labels < 0):
        raise ValueError('Expected nonnegative integer subject labels')
    return ids, [np.flatnonzero(labels == value) for value in ids]


def balanced_order(subjects, count, seed, epoch):
    """Same stateless equal-ID-with-replacement schedule in both arms."""
    ids, groups = subject_groups(subjects)
    rng = np.random.default_rng(random_seed(seed, 1, epoch))
    chosen = rng.integers(len(ids), size=count)
    result = np.empty(count, dtype=np.int64)
    for i, group in enumerate(groups):
        rows = np.flatnonzero(chosen == i)
        result[rows] = rng.choice(group, len(rows), replace=True)
    return result


def auxiliary_rows(subjects, config, update):
    """Independent real/condition draws from the same ID; auxiliary RNG only."""
    ids, groups = subject_groups(subjects)
    rng = np.random.default_rng(random_seed(config['seed'], 2, update))
    group = groups[int(rng.integers(len(ids)))]
    return (rng.choice(group, config['auxiliary_generated'], replace=True),
            rng.choice(group, config['auxiliary_reference'], replace=True))


def scaled_arrays(raw_r, raw_a, config):
    reference, transformed = {}, {}
    for key, raw in (('r', raw_r), ('a', raw_a)):
        center = raw.mean(0, dtype=np.float64).astype(np.float32)
        scale = raw.std(0, dtype=np.float64).astype(np.float32)
        # Moment-vector families may have very different physical units.
        families = [np.arange(raw.shape[1])] if key == 'r' else [np.arange(j, raw.shape[1], 7) for j in range(7)]
        for family in families:
            floor = max(float(np.median(scale[family])) * config['feature_scale_floor_fraction'], 1e-6)
            scale[family] = np.maximum(scale[family], floor)
        reference[key + '_center'], reference[key + '_scale'] = center, scale
        transformed[key] = np.asarray((raw - center) / scale / math.sqrt(raw.shape[1]), dtype=np.float32)
    return reference, transformed


def fit_bandwidths(features, gaze, subjects, config):
    ids, groups = subject_groups(subjects)
    rng = np.random.default_rng(random_seed(config['seed'], 3))
    count = config['bandwidth_pairs']
    selected = rng.integers(len(ids), size=count)
    left, right = np.empty(count, np.int64), np.empty(count, np.int64)
    for i, group in enumerate(groups):
        rows = np.flatnonzero(selected == i)
        left[rows], right[rows] = rng.choice(group, (2, len(rows)), replace=True)
    result = {}
    for key, data in (*features.items(), ('gaze', gaze)):
        distances = np.concatenate([np.sum((data[left[i:i+64]] - data[right[i:i+64]])**2, axis=1)
                                    for i in range(0, count, 64)])
        positive = distances[distances > 1e-12]
        if not len(positive):
            raise ValueError(f'No variable TRAIN features for {key}')
        result['bandwidth_' + key] = np.asarray(max(float(np.median(positive)), 1e-6), np.float32)
    return result


def verify_reference(folder, signature):
    info = _read(folder / 'manifest.json')
    _require(info['signature'] == signature and info['status'] == 'complete'
             and info['role'] == 'inner-TRAIN' and info['count'] == 9656, 'Reference provenance differs')
    for name, digest in info['sha256'].items():
        _require(_sha(folder / name) == digest, f'Changed TRAIN feature cache: {name}')
    return info


def prepare_reference(root, contract, train_config, output, cooling):
    config, signature = contract['config'], _signature(contract)
    folder = output / 'reference'
    if (folder / 'manifest.json').exists():
        return verify_reference(folder, signature)
    folder.mkdir(parents=True, exist_ok=True)
    training = PreparedRole(root, train_config, 'train')
    norm = _read(root / NORMALIZATION)
    pieces = {k: [] for k in ('r', 'std', 'mean', 'bandpower')}
    torch.set_num_threads(train_config['cpu_threads'])
    with threadpool_limits(limits=train_config['cpu_threads']), torch.no_grad():
        for start in range(0, len(training), 32):
            cooling.check()
            batch = training.batch(np.arange(start, min(start+32, len(training))), torch.device('cpu'))
            raw = native_features(batch[0], norm, train_config['data_scale'])
            for k in pieces:
                pieces[k].append(raw[k].numpy())
            if start % 1024 == 0:
                print(f'TRAIN feature reference {min(start+32,len(training))}/{len(training)}; no optimizer updates', flush=True)
    raw = {k: np.concatenate(v) for k, v in pieces.items()}
    del pieces
    amp = np.maximum(np.median(raw['std'], axis=0)*config['log_floor_fraction'], 1e-12).astype(np.float32)
    power = np.maximum(np.median(raw['bandpower'], axis=0)*config['log_floor_fraction'], 1e-12).astype(np.float32)
    a = moment_vector({k: torch.from_numpy(v) for k, v in raw.items()}, torch.from_numpy(amp), torch.from_numpy(power)).numpy()
    reference, transformed = scaled_arrays(raw['r'], a, config)
    reference.update(amplitude_floor=amp, power_floor=power)
    reference.update(fit_bandwidths(transformed, training.arrays['xy'], training.arrays['subject'], config))
    for key, array in transformed.items():
        _require(np.isfinite(array).all(), 'Nonfinite transformed TRAIN features')
        np.save(folder / f'{key}.npy', array, allow_pickle=False)
    np.savez(folder / 'scales.npz', **reference)
    info = dict(status='complete', signature=signature, role='inner-TRAIN', count=len(training),
                generated_samples=0, optimizer_updates=0, test_accessed=False, created_at_utc=_utc(),
                feature_shape={k: list(v.shape) for k,v in transformed.items()},
                sha256={name: _sha(folder/name) for name in ('r.npy','a.npy','scales.npz')})
    atomic_json(folder / 'manifest.json', info)
    return info


class ReferenceBank:
    def __init__(self, root, output, config, train_config, device):
        folder = output / 'reference'
        with np.load(folder / 'scales.npz', allow_pickle=False) as saved:
            scales = {k: saved[k] for k in saved.files}
        self.loss = AlignmentLoss(scales, _read(root / NORMALIZATION),
                                  data_scale=train_config['data_scale'], scales=config['kernel_scales']).to(device)
        self.arrays = {k: np.load(folder/f'{k}.npy', mmap_mode='r', allow_pickle=False) for k in ('r','a')}

    def rows(self, indices, device):
        return {k: torch.from_numpy(np.array(v[indices], copy=True)).to(device) for k,v in self.arrays.items()}
