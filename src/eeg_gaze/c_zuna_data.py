"""Frozen TRAIN/VALIDATION preparation for ZUNA; no TEST signal access."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import resample_poly

from .c_generator_control import atomic_json
from .c_generator_training import _read, _sha, _signature, _utc, _queue_lock
from .c_generator_training_data import open_training_data

CONFIG = 'configs/c_zuna_finetune_v1.json'
COUNTS = {'train': 9656, 'validation': 2051}
MONTAGE = 'provenance/reference_sources/c_generator/GSN-HydroCel-128.sfp'
MONTAGE_SHA = 'edd0bd8e690ed4ff6bbdafd73342c69d1ad39096c1ed7f0c76bd6dd997d767a2'


def read_config(root):
    c = _read(Path(root) / CONFIG)
    if (c['schema_version'], c['channels'], c['time_samples'], c['sample_rate'], c['num_subjects']) != (1, 128, 256, 256, 20):
        raise ValueError('Unexpected ZUNA data/model contract')
    if (c['work_seconds'], c['rest_seconds']) != (3600, 600):
        raise ValueError('The project hourly cooling rule must be preserved')
    if c['precision'] != 'bfloat16' or c['test_accessed'] or c['outer_validation_accessed']:
        raise ValueError('Unsupported precision or data role')
    if c['data_scale'] != 0.1 or c['noise_sigma'] != 0.1:
        raise ValueError('ZUNA data/noise scale changed')
    if not 0 < c['min_epochs'] < c['max_epochs'] or c['patience'] < 1:
        raise ValueError('Invalid stopping rule')
    for key in ('batch_size', 'accumulation_steps', 'validation_batch_size', 'lora_rank'):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f'Invalid {key}')
    for key in ('cache', 'output', 'readiness'):
        if not (Path(root) / c[key]).resolve().is_relative_to(Path(root).resolve()):
            raise ValueError('Output path leaves project')
    return c


def resample_eeg(x, config, *, to_native=True):
    x = np.asarray(x, dtype=np.float32)
    if x.shape[-2:] != (128, 500 if to_native else 256):
        raise ValueError('Unexpected channel/time shape')
    up, down = config['resample']['down_up' if to_native else 'up_up']
    out = resample_poly(x, up, down, axis=-1,
                        window=tuple(config['resample']['window']), padtype=config['resample']['padtype'])
    if out.shape[-1] != (256 if to_native else 500) or not np.isfinite(out).all():
        raise ValueError('Invalid resampled EEG')
    return np.asarray(out, dtype=np.float32, order='C')


def export_original_units(native, normalization, config):
    standardized = resample_eeg(np.asarray(native) / config['data_scale'], config, to_native=False)
    return (standardized * np.asarray(normalization['eeg_std'], np.float32)[None, :, None]
            + np.asarray(normalization['eeg_mean'], np.float32)[None, :, None])


def montage_positions(root):
    """Pinned nominal EGI template, cm -> m, fiducial transform -> MNE head axes."""
    import mne
    path = Path(root) / MONTAGE
    if _sha(path) != MONTAGE_SHA:
        raise ValueError('Frozen electrode template changed')
    rows = {s[0]: np.asarray(s[1:], float) * 0.01
            for line in path.read_text().splitlines() if (s := line.split())}
    names = [f'E{i}' for i in range(1, 129)]
    montage = mne.channels.make_dig_montage(ch_pos={n: rows[n] for n in names},
        nasion=rows['FidNz'], lpa=rows['FidT9'], rpa=rows['FidT10'], coord_frame='unknown')
    transform = mne.channels.compute_native_head_t(montage)
    xyz = mne.transforms.apply_trans(transform, np.stack([rows[n] for n in names]))
    # Same twelves/100-bin discretization used by the released ZUNA pipeline.
    clipped = int(((xyz < -0.12) | (xyz > 0.12)).sum())
    discrete = np.clip(((xyz + 0.12) / 0.24 * 100).astype(np.int64), 0, 99)
    positions = np.concatenate([np.column_stack((discrete, np.full(128, t))) for t in range(8)])
    return positions, dict(channel_names=names, coordinates_m=xyz.tolist(),
                           coordinate_frame='MNE head', template_sha256=MONTAGE_SHA,
                           participant_specific=False, clipped_coordinate_components=clipped,
                           discretization=dict(bounds_m=[-0.12, 0.12], bins=100),
                           token_order='coarse_time_then_electrode', source_unit='centimeter')


def processing_contract(config):
    return {k: config[k] for k in ('channels', 'time_samples', 'sample_rate', 'num_subjects',
                                  'data_scale', 'resample', 'normalization')}


def verify_cache(root, config, *, hash_arrays=True):
    root = Path(root)
    directory = root / config['cache']
    info = _read(directory / 'manifest.json')
    if info['status'] != 'complete' or info['counts'] != COUNTS or info['processing'] != processing_contract(config):
        raise ValueError('Prepared data contract mismatch')
    if info['data_code_sha256'] != _sha(Path(__file__)):
        raise ValueError('Preparation code changed after cache creation')
    for path, digest in info['source_bindings'].items():
        if _sha(root / path) != digest:
            raise ValueError(f'Frozen data binding changed: {path}')
    if hash_arrays:
        for path, digest in info['files'].items():
            if _sha(directory / path) != digest:
                raise ValueError(f'Prepared array checksum mismatch: {path}')
    return info


def prepare(root):
    root = Path(root).resolve()
    c = read_config(root)
    output = root / c['cache']
    with _queue_lock(output):
        if (output / 'manifest.json').exists():
            info = verify_cache(root, c)
            print(json.dumps({'status': 'reused_verified_cache', 'counts': info['counts']}), flush=True)
            return info
        positions, geometry = montage_positions(root)
        np.save(output / 'positions.npy', positions)
        atomic_json(output / 'geometry.json', geometry)
        start = time.perf_counter()
        diagnostics = []
        with open_training_data(root) as data:
            source_bindings = dict(data.spec.input_sha256)
            for path in ('artifacts/c_generator_normalization_v1/normalization.json', MONTAGE):
                source_bindings[path] = _sha(root / path)
            for role, count in COUNTS.items():
                view = getattr(data, role)
                if len(view) != count:
                    raise ValueError('Frozen role count changed')
                target = output / f'{role}_eeg.npy'
                temporary = target.with_suffix('.npy.partial')
                arr = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32, shape=(count, 128, 256))
                xy = np.empty((count, 2), np.float32)
                for cursor in range(0, count, 32):
                    end = min(cursor + 32, count)
                    batch = view.get_batch(range(cursor, end))
                    native = resample_eeg(batch['eeg'], c)
                    arr[cursor:end] = native * c['data_scale']
                    xy[cursor:end] = batch['xy']
                    if role == 'train' and cursor < 64:
                        rebuilt = resample_eeg(native, c, to_native=False)
                        for sl in (slice(None), slice(25, -25)):
                            a, b = batch['eeg'][..., sl], rebuilt[..., sl]
                            diagnostics.append(dict(train_positions=[cursor, end], region='all' if sl.start is None else 'central_900ms',
                                relative_rms_error=float(np.sqrt(np.mean((a-b).astype(np.float64)**2) / np.mean(a.astype(np.float64)**2))),
                                normalized_rmse=float(np.sqrt(np.mean((a-b).astype(np.float64)**2)))))
                    if cursor % 1024 == 0:
                        print(f'Preparing {role}: {end}/{count}', flush=True)
                arr.flush()
                del arr
                temporary.replace(target)
                np.save(output / f'{role}_xy.npy', xy)
                np.save(output / f'{role}_subject.npy', view.subject_indices)
                np.save(output / f'{role}_source_index.npy', view.source_indices)
            info = dict(status='complete', created_at_utc=_utc(), counts=COUNTS,
                processing=processing_contract(c), data_code_sha256=_sha(Path(__file__)),
                source_bindings=source_bindings, source_archive_sha256=data.spec.archive_sha256,
                subject_to_index=data.spec.subject_to_index,
                source_archive_path=str(data.spec.archive_path),
                inner_test_accessed=False, outer_validation_accessed=False, outer_test_accessed=False,
                preparation_seconds=time.perf_counter()-start, geometry=geometry,
                roundtrip_train_only=diagnostics,
                normalization_sha256=source_bindings['artifacts/c_generator_normalization_v1/normalization.json'])
        info['files'] = {p.name: _sha(p) for p in output.iterdir()
                         if p.suffix in ('.npy', '.json') and p.name != 'manifest.json'}
        atomic_json(output / 'manifest.json', info)
        print(json.dumps({'status': 'prepared', 'counts': COUNTS, 'seconds': info['preparation_seconds'],
                          'roundtrip': diagnostics, 'clipped_coordinates': geometry['clipped_coordinate_components']}), flush=True)
        return info


class PreparedRole:
    def __init__(self, root, config, role):
        if role not in COUNTS:
            raise ValueError('Only inner TRAIN/VALIDATION are permitted')
        folder = Path(root) / config['cache']
        self.arrays = {k: np.load(folder / f'{role}_{k}.npy', mmap_mode='r', allow_pickle=False)
                       for k in ('eeg', 'xy', 'subject', 'source_index')}
        if len(self.arrays['eeg']) != COUNTS[role]:
            raise ValueError('Role count mismatch')

    def __len__(self):
        return len(self.arrays['eeg'])

    def batch(self, indices, device):
        import torch
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or not len(indices) or min(indices) < 0 or max(indices) >= len(self):
            raise ValueError('Invalid role positions')
        return tuple(torch.from_numpy(np.array(self.arrays[k][indices], copy=True)).to(device)
                     for k in ('eeg', 'xy', 'subject'))
