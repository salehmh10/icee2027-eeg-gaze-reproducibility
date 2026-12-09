"""Launch the explicitly selected G6 epoch30 production bank.

The previously validated sampler and journal remain unchanged. This entry point
checks the selection, frozen TRAIN conditions, measured timing and disk space
without model inference, then delegates production/resume to that same sampler.
"""
from pathlib import Path
import math
import shutil

import numpy as np

from .c_generator_training import _read, _require, _sha, _signature
from .c_generator_g6_sampling import preflight as sampling_preflight, _load_conditions, run as sample

CHECKPOINT = 'milestone_epoch_030.pt'
CANDIDATE = 'g6_epoch_030_euler_100'
VALIDATED = f'artifacts/c_generator_g6_sampling_v1/validation/{CANDIDATE}/milestone_epoch_030'
OUTPUT = f'artifacts/c_generator_g6_sampling_v1/production/{CANDIDATE}/milestone_epoch_030'
REVIEW = 'artifacts/c_generator_g6_predictor_check_v1'


def estimate(seconds_per_500, count=13793, *, hourly_rest=False):
    seconds_per_500 = float(seconds_per_500)
    _require(math.isfinite(seconds_per_500) and seconds_per_500 > 0, 'Invalid historical sampling time')
    nominal = seconds_per_500 * count / 500
    active = [nominal * 1.08, nominal * 1.30]
    def including_rest(seconds):
        rests = max(0, math.ceil(seconds / 3600) - 1) if hourly_rest else 0
        return seconds + 600 * rests
    return dict(measured_seconds_per_500=seconds_per_500,
                nominal_compute_seconds=nominal, active_seconds_range=active,
                elapsed_seconds_range=[including_rest(x) for x in active],
                assumption='Historical extrapolation plus 8-30 percent I/O and speed margin; not a guarantee',
                work_seconds=3600, rest_seconds=600 if hourly_rest else 0)


def verify_selected_checkpoint(production, validated):
    _require(production['mode'] == 'production' and production['count'] == 13793,
             'Expected the full production bank')
    _require(Path(production['checkpoint']).name == CHECKPOINT,
             'This entry point is fixed to the selected epoch30 checkpoint')
    for key in ('checkpoint', 'checkpoint_sha256', 'training_signature', 'normalization_sha256',
                'sampling_steps', 'batch_size', 'precision', 'sampler', 'clipping'):
        _require(production[key] == validated[key], f'Selected validation protocol changed: {key}')


def preflight(root, *, hourly_rest=False):
    """Metadata/hash checks and cached training labels only; zero model work."""
    root = Path(root).resolve()
    production = sampling_preflight(root, CHECKPOINT, mode='production', hourly_rest=hourly_rest)
    validation = _read(root/VALIDATED/'manifest.json')
    _require(_signature(validation['contract']) == validation['signature'], 'Validation manifest changed')
    verify_selected_checkpoint(production, validation['contract'])
    review = _read(root/REVIEW/'manifest.json')
    reviewed = _read(root/REVIEW/'summary.json')
    _require(_signature(review['contract']) == review['signature'] == reviewed['signature']
             and reviewed['status'] == 'completed', 'Selected checkpoint evaluation is incomplete')
    # These exact bank bytes/provenance were used in the completed predictor check.
    for relative in (f'{VALIDATED}/manifest.json', f'{VALIDATED}/bank/result.json'):
        _require(_sha(root/relative) == review['contract']['consumed_sha256'][relative],
                 f'Reviewed validation evidence changed: {relative}')
    evaluated = {r['predictor'] for r in reviewed['results'] if r['candidate'] == CANDIDATE}
    _require(evaluated == {'pyramidal_cnn', 'sf_raw'}, 'Missing selected checkpoint predictor evaluation')
    timing = _read(root/VALIDATED/'bank/result.json')
    _require(timing['status'] == 'completed' and timing['samples'] == 500
             and timing['identity'] == dict(signature=validation['signature'], candidate=CANDIDATE)
             and timing['units'] == 'original_archive_eeg_units', 'Invalid timing reference')
    conditions, normalization, real = _load_conditions(root, production)
    _require(real is None, 'Production must not load validation EEG')
    count = production['count']
    unique_sources = len(np.unique(conditions['source_index']))
    _require(unique_sources == 9656, 'Incomplete inner TRAIN coverage')
    subject_values, subject_counts = np.unique(conditions['subject_index'], return_counts=True)
    stimulus_values, stimulus_counts = np.unique(conditions['stimulus_index'], return_counts=True)
    bank_file = root/OUTPUT/'bank/eeg.npy'
    # The writer preallocates the full bank; an existing partial bank resumes in place.
    new_bytes = 0 if bank_file.exists() else count*128*500*4 + 4096
    free = shutil.disk_usage(root).free
    required = new_bytes + 1024**3
    _require(free >= required, f'Insufficient disk space: need {required/1024**3:.2f} GiB free')
    existing_manifest = root/OUTPUT/'manifest.json'
    if existing_manifest.exists():
        _require(_read(existing_manifest) == dict(contract=production, signature=_signature(production)),
                 'Existing production contract differs; use its original rest policy and source files')
    return dict(status='ready', checkpoint=CHECKPOINT, epoch=30, candidate=CANDIDATE,
                sampling_contract_signature=_signature(production), samples=count, channels=128,
                time_samples=500, sampling_steps=100, batch_size=4, storage_units=timing['units'],
                subject_count=len(normalization['subject_to_index']),
                unique_inner_train_source_rows=unique_sources,
                subject_counts={str(k):int(v) for k,v in zip(subject_values,subject_counts)},
                stimulus_counts={str(k):int(v) for k,v in zip(stimulus_values,stimulus_counts)},
                condition_policy='Exact previous production conditions and order; proportions preserved, not equalized',
                hourly_rest=hourly_rest, training_steps=0, generated_samples=0,
                timing=estimate(timing['generation_seconds'], count, hourly_rest=hourly_rest),
                disk=dict(bank_bytes=count*128*500*4, required_free_bytes=required, free_bytes=free),
                output=str(root/OUTPUT))


def run(root, *, hourly_rest=False):
    ready = preflight(root, hourly_rest=hourly_rest)
    low, high = ready['timing']['elapsed_seconds_range']
    print(f'G6 epoch30 ready: {ready["samples"]} TRAIN-conditioned signals, '
          f'128 channels x 500 points, Euler100, batch4; estimated {low/3600:.1f}-{high/3600:.1f} hours.', flush=True)
    print('Output:', ready['output'], flush=True)
    return sample(root, CHECKPOINT, mode='production', hourly_rest=hourly_rest)
