"""New TRAIN-only feature reference and descriptive recording-amplitude audit."""
from pathlib import Path
import json
import numpy as np

from .c_generator_control import atomic_json
from .c_generator_training import _read, _require, _sha, _utc
from .c_generator_g6_training import _atomic_npz
from .c_g8_distribution_finetune_loss import matched_features, FEATURE_VERSION
from .development_data import _object_fields, _space, _value_end


def fit_reference(std, bandpower, subjects, source_indices, policy):
    """Fit fixed floors/scales on supplied TRAIN rows; never fit on validation."""
    std, power = np.asarray(std, dtype=np.float64), np.asarray(bandpower, dtype=np.float64)
    subjects, sources = np.asarray(subjects), np.asarray(source_indices)
    _require(std.ndim == 2 and len(std) > 0 and power.shape == (*std.shape, 5), 'Feature shapes differ')
    _require(subjects.shape == sources.shape == (len(std),) and subjects.dtype.kind in 'iu'
             and sources.dtype.kind in 'iu' and len(np.unique(sources)) == len(sources), 'Bad TRAIN metadata')
    _require(np.isfinite(std).all() and np.isfinite(power).all() and np.all(std >= 0)
             and np.all(power >= 0), 'Invalid TRAIN features')
    for key in ('amplitude_floor_relative', 'bandpower_floor_relative',
                'subject_scale_floor_global_fraction', 'absolute_log_scale_floor'):
        _require(np.isfinite(policy[key]) and policy[key] > 0, f'Invalid floor: {key}')
    _require(policy['role'] == 'inner_train_only', 'Only TRAIN reference fitting is allowed')
    positive_std, positive_power = std[std > 0], power[power > 0]
    _require(len(positive_std) and len(positive_power), 'TRAIN feature family is entirely zero')
    amplitude_floor = np.full(std.shape[1], max(float(np.median(positive_std))*policy['amplitude_floor_relative'],
                                               np.finfo(np.float32).tiny), dtype=np.float32)
    bandpower_floor = np.full(power.shape[1:], max(float(np.median(positive_power))*policy['bandpower_floor_relative'],
                                                 np.finfo(np.float32).tiny), dtype=np.float32)
    log = np.concatenate((np.log10(np.maximum(std, amplitude_floor))[..., None],
                          np.log10(np.maximum(power, bandpower_floor))), axis=-1)
    global_scale = log.std(axis=0, ddof=0)
    floor = np.maximum(policy['subject_scale_floor_global_fraction']*global_scale,
                       policy['absolute_log_scale_floor'])
    ids = np.unique(subjects)
    scales = []
    for subject in ids:
        rows = subjects == subject
        _require(rows.sum() >= 2, 'At least two TRAIN rows per subject required')
        scales.append(np.maximum(log[rows].std(axis=0, ddof=0), floor))
    return dict(subject_indices=ids.astype(np.int64), amplitude_floor=amplitude_floor,
        bandpower_floor=bandpower_floor, feature_scale=np.asarray(scales, dtype=np.float32),
        global_feature_scale=global_scale.astype(np.float32), train_subject_indices=subjects.astype(np.int64),
        source_indices=sources.astype(np.int64), train_std=std.astype(np.float32), train_bandpower=power.astype(np.float32))


def _amplitude(values):
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    result = dict(count=len(ordered), minimum=float(ordered[0]), maximum=float(ordered[-1]),
                  quantiles=np.quantile(ordered, [.05, .25, .5, .75, .95]).tolist())
    positive = ordered[ordered > 0]
    if len(positive) >= 2:
        index = int(np.argmax(np.diff(np.log10(positive))))
        result['largest_adjacent_positive_gap'] = [float(positive[index]), float(positive[index+1])]
    return result


def amplitude_audit(reference, subject_to_index, source_rows):
    """Associate cached TRAIN amplitudes with existing recording metadata only."""
    inverse = {int(v): str(k) for k, v in subject_to_index.items()}
    medians = np.median(reference['train_std'].astype(np.float64), axis=1)
    groups, subjects, rows = {}, {}, []
    for index, (source, label, value) in enumerate(zip(reference['source_indices'], reference['train_subject_indices'], medians)):
        subject = inverse[int(label)]
        metadata = source_rows.get(int(source), {}).get('source_match') or {}
        record = dict(position=index, source_index=int(source), subject_id=subject,
            median_channel_temporal_std_original_units=float(value),
            recording_id=metadata.get('recording_id'), run=metadata.get('run'),
            block_on_event_index_zero_based=metadata.get('block_on_event_index_zero_based'))
        rows.append(record)
        subjects.setdefault(subject, []).append(value)
        key = (subject, str(record['recording_id']), str(record['run']))
        groups.setdefault(key, []).append(value)
    return dict(role='inner_train', sample_count=len(rows), units='original_archive_eeg_units',
        definition='Median across channels of temporal standard deviation in each TRAIN window',
        quantile_levels=[.05, .25, .5, .75, .95],
        per_subject={key: _amplitude(values) for key, values in subjects.items()},
        per_recording=[dict(subject_id=key[0], recording_id=key[1], run=key[2], **_amplitude(values))
                       for key, values in sorted(groups.items())],
        rows=rows, interpretation='Recording association only; no causal diagnosis, filtering, rescaling or extra conditioning',
        validation_used=False, test_used=False, automatic_data_removal=False)


def _train_recording_metadata(payload, source_indices):
    """Decode recording fields for authorized TRAIN rows, never target values.

    The manifest is scanned lexically. For each sample, field locations are
    collected first so ``sample_index`` is decoded before all other values,
    regardless of JSON field order. Unselected rows and irrelevant nested
    values (including ``source_xy``) are skipped without JSON value decoding.
    Only the three descriptive recording fields are extracted from an eligible
    row's ``source_match``; no complete source-match object is decoded.
    """
    sources = np.asarray(source_indices)
    _require(sources.ndim == 1 and len(sources) > 0 and sources.dtype.kind in 'iu'
             and np.all(sources >= 0) and len(np.unique(sources)) == len(sources),
             'Authorized TRAIN source indices must be unique nonnegative integers')
    authorized = set(map(int, sources))
    text = payload.decode('utf-8-sig') if isinstance(payload, bytes) else payload
    _require(isinstance(text, str), 'Recording metadata must be JSON text or bytes')
    selected, samples_seen = {}, False
    allowed = ('recording_id', 'run', 'block_on_event_index_zero_based')

    def decode_scalar(left, right):
        # Recording fields are scalars. Reject a container without decoding it
        # so malformed metadata cannot smuggle another target-bearing object.
        _require(text[left] not in '[{', 'Recording metadata field must be scalar')
        return json.loads(text[left:right])

    for key, start, end in _object_fields(text):
        if key != 'samples':
            continue
        samples_seen = True
        _require(text[start] == '[', 'Expected metadata sample array')
        position = _space(text, start + 1)
        while position < end and text[position] != ']':
            row_end = _value_end(text, position)
            fields = {name: (left, right) for name, left, right in _object_fields(text, position)}
            _require('sample_index' in fields, 'Sample lacks source index')
            index = decode_scalar(*fields['sample_index'])
            _require(type(index) is int and index >= 0, 'Sample source index must be a nonnegative integer')
            if index in authorized:
                _require(index not in selected, 'Repeated authorized TRAIN source index')
                _require('split' in fields and 'status' in fields, 'TRAIN recording role metadata missing')
                split = decode_scalar(*fields['split'])
                status = decode_scalar(*fields['status'])
                _require(split == 'train' and status == 'retained', 'Recording metadata is outside outer TRAIN')
                match = {name: None for name in allowed}
                if 'source_match' in fields:
                    left, right = fields['source_match']
                    if text[left:right].strip() != 'null':
                        _require(text[left] == '{', 'source_match must be a metadata object or null')
                        for name, value_start, value_end in _object_fields(text, left):
                            if name in allowed:
                                match[name] = decode_scalar(value_start, value_end)
                selected[index] = dict(source_match=match)
            position = _space(text, row_end)
            _require(position < end and text[position] in ',]', 'Invalid metadata sample separator')
            if text[position] == ',':
                position = _space(text, position + 1)
    _require(samples_seen and set(selected) == authorized, 'Missing TRAIN recording metadata')
    return selected


def prepare_reference(root, output, data, config, signature, boundary):
    """Called only after explicit manual launch; one bounded CPU pass over TRAIN."""
    import torch
    root, output = Path(root), Path(output)
    path, meta_path = output/'feature_reference.npz', output/'feature_reference.json'
    _require(data.train.role == 'train' and np.array_equal(data.train.source_indices, data.spec.train_indices),
             'Reference must be exactly the authorized inner TRAIN role')
    if meta_path.exists():
        meta = _read(meta_path)
        _require(meta['signature'] == signature and meta['feature_version'] == FEATURE_VERSION
                 and meta['sha256'] == _sha(path) and meta['role'] == 'inner_train', 'TRAIN reference changed')
        with np.load(path, allow_pickle=False) as saved:
            reference = {k: saved[k].copy() for k in saved.files}
        _require(np.array_equal(reference['source_indices'], data.train.source_indices)
                 and np.array_equal(reference['train_subject_indices'], data.train.subject_indices), 'TRAIN rows changed')
        _require(_sha(output/'train_amplitude_audit.json') == meta['audit_sha256'], 'TRAIN amplitude audit changed')
        return reference, meta['sha256']
    std, power = [], []
    step = config['reference']['batch_size']
    for start in range(0, len(data.train), step):
        boundary()
        batch = data.train.get_batch(range(start, min(start+step, len(data.train))))
        with torch.no_grad():
            features = matched_features(torch.from_numpy(batch['eeg']), data.normalization)
        std.append(features['std'].numpy())
        power.append(features['bandpower'].numpy())
        if start % (step*50) == 0:
            print(f'TRAIN-only feature reference: {min(start+step,len(data.train))}/{len(data.train)}; no optimizer updates.', flush=True)
    reference = fit_reference(np.concatenate(std), np.concatenate(power), data.train.subject_indices,
                              data.train.source_indices, config['reference'])
    _atomic_npz(path, reference)
    # The standard role helper strips source_match because it also contains
    # targets. Extract only authorized TRAIN recording fields lexically.
    source_rows = _train_recording_metadata(
        (root/'artifacts/a0_20261022/split_manifest.json').read_bytes(), reference['source_indices'])
    audit = amplitude_audit(reference, data.spec.subject_to_index, source_rows)
    atomic_json(output/'train_amplitude_audit.json', audit)
    digest = _sha(path)
    atomic_json(meta_path, dict(signature=signature, sha256=digest, role='inner_train', count=len(data.train),
        feature_version=FEATURE_VERSION, source_indices_match_frozen_split=True, validation_used=False, test_used=False,
        audit_sha256=_sha(output/'train_amplitude_audit.json'), policy=config['reference'], created_at_utc=_utc()))
    return reference, digest
