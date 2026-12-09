"""Verified A/B prediction reuse and optional frozen B+ feature caching.

Nothing is read or executed on import. Prediction reuse never opens raw EEG or
weights. Test arrays require a separately frozen, validation-only B+ selection,
even though the historical A/B test was already released. Feature extraction is
an explicit call and additionally requires the original guarded dataset type.
"""
from __future__ import annotations

from pathlib import Path

from . import research_bplus_common as common


_ALIGNMENT_FIELDS = {'source_indices', 'subject_ids', 'targets_xy', 'targets_xy_float64'}


def _output_file(relative):
    common.require(isinstance(relative, str) and relative, 'Missing B+ relative artifact path')
    value = Path(relative)
    common.require(not value.is_absolute() and '..' not in value.parts, 'Unsafe B+ artifact path')
    path = (common.OUTPUT / value).resolve()
    common.require(path.is_relative_to(common.OUTPUT.resolve()), 'Artifact escapes B+ output')
    return path


def _hash_string(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _alignment_hash(aligned):
    return common.canonical_hash({name: array.tolist() for name, array in aligned.items()})


def _verify_parent(parent, prepared):
    common.require(isinstance(parent, dict), 'Expected frozen A/B preparation')
    if prepared is not None:
        verified = common.verify_prepared(prepared)
        common.require(verified == parent, 'B+ parent preparation differs')
    else:
        from .research_final_common import verify_sources
        verify_sources(parent)
    path = common.PARENT / 'prepared.json'
    common.require(common.read_json(path) == parent, 'A/B preparation differs from its saved copy')
    return common.digest(path)


def guard_test_selection(prepared, selection):
    """Verify every validation evidence file before permitting B+ test arrays.

    This gate hashes completed validation NPZ bytes without loading them. It
    does not score, select, infer, train, or create a release on the user's behalf.
    """
    common.require(isinstance(prepared, dict) and isinstance(selection, dict),
                   'B+ test arrays require explicit prepared data and a frozen validation selection')
    common.require(selection.get('status') == 'frozen_from_validation',
                   'B+ test arrays require a frozen validation selection')
    parent = common.verify_prepared(prepared)
    prepared_hash = common.digest(common.OUTPUT / 'prepared.json')
    path = common.OUTPUT / 'selection.json'
    common.require(common.read_json(path) == selection
                   and selection.get('prepared_sha256') == prepared_hash
                   and selection.get('test_used_for_selection', False) is False
                   and selection.get('split_used_for_selection', 'validation') == 'validation',
                   'B+ test selection differs from its saved preparation binding')
    budgets = prepared['config']['calibration_budgets']
    model_k = selection.get('model_k')
    common.require(type(selection.get('common_k')) is int and selection['common_k'] in budgets
                   and isinstance(model_k, dict) and set(model_k) == set(parent['report_roster'])
                   and all(type(value) is int and value in budgets for value in model_k.values()),
                   'B+ selected budgets or complete model roster differ')
    summary_path = common.OUTPUT / 'validation_summary.json'
    summary_hash = common.digest(summary_path)
    common.require(selection.get('validation_summary_sha256') == summary_hash,
                   'B+ selected validation summary changed')
    summary = common.read_json(summary_path)
    subjects = sorted(prepared['partitions']['validation'])
    common.require(summary.get('status') == 'completed_validation'
                   and summary.get('prepared_sha256') == prepared_hash
                   and summary.get('split', 'validation') == 'validation'
                   and summary.get('test_arrays_accessed', False) is False
                   and summary.get('test_used_for_selection', False) is False,
                   'B+ summary is not completed validation-only evidence')
    common.require(summary.get('subject_ids') == subjects
                   and selection.get('all_validation_subjects_used') == subjects
                   and summary.get('report_roster') == parent['report_roster'],
                   'B+ selection must cover all validation subjects and all parent models')
    jobs = selection.get('validation_job_sha256')
    common.require(isinstance(jobs, dict) and bool(jobs)
                   and jobs == summary.get('validation_job_sha256'),
                   'B+ selection lacks the complete validation job evidence')
    arrays_evidence = {}
    for relative, expected in jobs.items():
        job_path = _output_file(relative)
        common.require(job_path.suffix == '.json' and _hash_string(expected)
                       and common.digest(job_path) == expected,
                       'B+ selected validation job changed: ' + relative)
        job = common.read_json(job_path)
        common.require(job.get('status') == 'completed' and job.get('split') == 'validation'
                       and job.get('prepared_sha256') == prepared_hash
                       and job.get('subjects') == subjects
                       and job.get('partition_sha256')
                       == common.canonical_hash(prepared['partitions']['validation'])
                       and job.get('test_arrays_accessed', False) is False,
                       'B+ test release contains incomplete or non-validation job evidence')
        arrays_path = _output_file(job.get('arrays_path'))
        common.require(arrays_path.suffix == '.npz' and _hash_string(job.get('arrays_sha256'))
                       and common.digest(arrays_path) == job['arrays_sha256'],
                       'B+ selected validation job arrays changed')
        arrays_evidence[job['arrays_path']] = job['arrays_sha256']
    common.require(common.digest(summary_path) == summary_hash
                   and common.read_json(path) == selection,
                   'B+ validation selection changed while checking release')
    return {'selection_sha256': common.digest(path),
            'validation_summary_sha256': summary_hash,
            'validation_job_sha256': dict(jobs), 'validation_arrays_sha256': arrays_evidence}


def _check_alignment(aligned, count):
    import numpy as np

    common.require(set(aligned) == _ALIGNMENT_FIELDS, 'Unexpected prediction alignment schema')
    indices, subjects = aligned['source_indices'], aligned['subject_ids']
    targets, targets64 = aligned['targets_xy'], aligned['targets_xy_float64']
    common.require(indices.dtype == np.dtype('int64') and indices.shape == (count,)
                   and count > 0 and indices[0] >= 0 and np.all(indices[1:] > indices[:-1]),
                   'Prediction source indices are not unique ordered int64 rows')
    common.require(subjects.dtype.kind == 'U' and subjects.shape == (count,)
                   and all(isinstance(value, str) and value for value in subjects.tolist()),
                   'Prediction subject IDs must be a nonempty Unicode vector')
    common.require(targets.dtype == np.dtype('float32') and targets64.dtype == np.dtype('float64')
                   and targets.shape == targets64.shape == (count, 2)
                   and np.isfinite(targets).all() and np.isfinite(targets64).all()
                   and np.array_equal(targets, targets64.astype(np.float32)),
                   'Prediction targets must retain the original finite float32/float64 alignment')


def _check_partitions(aligned, split, prepared):
    if prepared is None:
        return
    partitions = prepared.get('partitions', {}).get(split)
    common.require(isinstance(partitions, dict) and bool(partitions),
                   'Missing B+ fixed support/query partition metadata')
    lookup = {}
    for subject, partition in partitions.items():
        support, query = partition['support_indices'], partition['query_indices']
        common.require(support and query and not set(support) & set(query),
                       'B+ support and query metadata overlap or are empty')
        for index in [*support, *query]:
            common.require(type(index) is int and index >= 0 and index not in lookup,
                           'B+ partition repeats or corrupts a source index')
            lookup[index] = subject
    common.require(aligned['source_indices'].tolist() == sorted(lookup)
                   and aligned['subject_ids'].tolist() == [lookup[index] for index in sorted(lookup)],
                   'A/B prediction rows disagree with B+ partition metadata')


def load_prediction_cache(parent, split, *, test_selection=None, bplus_prepared=None):
    """Read exactly the 106 saved prediction streams; never rerun old models."""
    common.require(split in ('validation', 'test'), 'B+ caches accept validation or test only')
    release = None
    if split == 'test':
        # This must precede even the first np.load of an existing test cache.
        release = guard_test_selection(bplus_prepared, test_selection)
    parent_hash = _verify_parent(parent, bplus_prepared)
    summary_path = common.PARENT / f'{split}_summary.json'
    summary_hash = common.digest(summary_path)
    if bplus_prepared is not None:
        relative = summary_path.relative_to(common.ROOT).as_posix()
        common.require(bplus_prepared['input_sha256'].get(relative) == summary_hash,
                       'B+ preparation does not bind the unchanged parent summary')
    summary = common.read_json(summary_path)
    members = [*parent['members'], parent['mean_baseline']]
    identities = [member['member_id'] for member in members]
    common.require(len(members) == len(set(identities)) == 106,
                   'Need all 105 saved predictors plus the fixed mean baseline')
    count = parent['config']['expected_counts'][split]
    expected_status = 'completed_validation' if split == 'validation' else 'completed_frozen_test'
    common.require(summary.get('status') == expected_status
                   and summary.get('prepared_sha256') == parent_hash
                   and summary.get('sample_count') == count
                   and summary.get('training_performed') is False
                   and summary.get('calibration_performed') is False
                   and summary.get('test_arrays_accessed') is (split == 'test'),
                   'Parent prediction summary is incomplete or has changed scope')
    expected_paths = {
        f'predictions/{split}/{common.safe_stem(identity)}.json' for identity in identities}
    record_evidence = summary.get('prediction_record_sha256')
    common.require(isinstance(record_evidence, dict) and set(record_evidence) == expected_paths,
                   'Parent summary lacks the complete 106-stream prediction evidence')

    import numpy as np

    aligned, predictions, arrays_evidence = None, {}, {}
    for member in members:
        stem = common.safe_stem(member['member_id'])
        relative = f'predictions/{split}/{stem}.json'
        record_path = common.PARENT / relative
        array_path = record_path.with_suffix('.npz')
        common.require(common.digest(record_path) == record_evidence[relative],
                       'Parent prediction record changed: ' + relative)
        record = common.read_json(record_path)
        common.require(record.get('schema_version') == 2 and record.get('status') == 'completed'
                       and record.get('split') == split and record.get('member_id') == member['member_id']
                       and record.get('member_sha256') == common.canonical_hash(member)
                       and record.get('prepared_sha256') == parent_hash
                       and record.get('alignment_sha256') == summary['alignment_sha256']
                       and record.get('training_performed') is False
                       and record.get('calibration_performed') is False
                       and record.get('test_arrays_accessed') is (split == 'test')
                       and common.digest(array_path) == record.get('prediction_sha256'),
                       'Parent prediction provenance differs: ' + member['member_id'])
        with np.load(array_path, allow_pickle=False) as saved:
            common.require(set(saved.files) == _ALIGNMENT_FIELDS | {'predicted_xy'},
                           'Unexpected parent prediction array schema')
            current = {name: np.array(saved[name], copy=True) for name in _ALIGNMENT_FIELDS}
            prediction = np.array(saved['predicted_xy'], copy=True)
        _check_alignment(current, count)
        target_dtype = np.dtype('float64' if member.get('target_dtype') == 'float64' else 'float32')
        # XGBoost's native predictor returns float32 even though its historical
        # targets and scoring use float64. The frozen A/B adapter preserves that
        # array without casting. Target dtype is not a prediction dtype field.
        prediction_dtype = (np.dtype('float32')
                            if member.get('kind') == 'part_a_classical'
                            and member.get('experiment') == 'xgboost' else target_dtype)
        common.require(prediction.dtype == prediction_dtype and prediction.shape == (count, 2)
                       and np.isfinite(prediction).all()
                       and record.get('target_dtype') == str(target_dtype),
                       'Parent prediction dtype, shape, or finite values differ')
        if aligned is None:
            aligned = current
            common.require(_alignment_hash(aligned) == summary['alignment_sha256']
                           and sorted(set(aligned['subject_ids'].tolist())) == summary['subject_ids'],
                           'Parent source/target alignment hash differs')
            _check_partitions(aligned, split, bplus_prepared)
        else:
            common.require(all(current[name].dtype == aligned[name].dtype
                               and np.array_equal(current[name], aligned[name]) for name in _ALIGNMENT_FIELDS),
                           'Parent prediction streams disagree on source/subject/target alignment')
        common.require(common.digest(array_path) == record['prediction_sha256']
                       and common.digest(record_path) == record_evidence[relative],
                       'Parent prediction changed while being read')
        predictions[member['member_id']] = prediction
        arrays_evidence[array_path.relative_to(common.PARENT).as_posix()] = record['prediction_sha256']
    common.require(common.digest(summary_path) == summary_hash
                   and common.digest(common.PARENT / 'prepared.json') == parent_hash,
                   'Parent cache authorization changed during reuse')
    if split == 'test':
        common.require(guard_test_selection(bplus_prepared, test_selection) == release,
                       'B+ test selection changed during prediction reuse')
    return {'aligned': aligned, 'predictions': predictions,
            'evidence': {'split': split, 'parent_prepared_sha256': parent_hash,
                         'parent_summary_sha256': summary_hash,
                         'alignment_sha256': summary['alignment_sha256'],
                         'prediction_record_sha256': dict(record_evidence),
                         'prediction_arrays_sha256': arrays_evidence,
                         'bplus_test_release': release}}


def cached_features(member, dataset, parent, prepared, aligned, frozen_prediction,
                    device='cuda', microbatch=None, *, test_selection=None):
    """Verify/reuse a feature cache, or explicitly extract once if it is missing.

    ``aligned`` and ``frozen_prediction`` must come from ``load_prediction_cache``.
    A missing cache is the only branch that calls a neural model. This function
    never opens its own EEG dataset and never changes a base model artifact.
    """
    import numpy as np
    from . import research_bplus_features as extractor

    split = getattr(dataset, 'split', None)
    common.require(split in ('validation', 'test'), 'Features require a validation/test split')
    release = guard_test_selection(prepared, test_selection) if split == 'test' else None
    parent_hash = _verify_parent(parent, prepared)
    extractor._require_dataset(dataset)
    common.require(member in parent['members'] and extractor.is_neural_member(member),
                   'Feature member is not one of the frozen neural parent predictors')
    _check_alignment(aligned, len(dataset))
    _check_partitions(aligned, split, prepared)
    common.require(np.asarray(dataset.indices).dtype == np.dtype('int64')
                   and np.array_equal(dataset.indices, aligned['source_indices'])
                   and list(dataset.subject_ids) == aligned['subject_ids'].tolist(),
                   'Feature dataset differs from the verified prediction row order')
    frozen_prediction = np.asarray(frozen_prediction)
    common.require(frozen_prediction.dtype == np.dtype('float32')
                   and frozen_prediction.shape == (len(dataset), 2)
                   and np.isfinite(frozen_prediction).all(), 'Invalid frozen neural prediction array')
    spec = extractor.feature_spec(member)
    directory = common.OUTPUT / 'features' / split
    stem = common.safe_stem(member['member_id'])
    array_path, record_path = directory / f'{stem}.npz', directory / f'{stem}.json'
    binding = {
        'schema_version': 1, 'protocol_id': common.PROTOCOL_ID, 'status': 'completed',
        'split': split, 'member_id': member['member_id'],
        'member_sha256': common.canonical_hash(member),
        'prepared_sha256': common.digest(common.OUTPUT / 'prepared.json'),
        'parent_prepared_sha256': parent_hash, 'alignment_sha256': _alignment_hash(aligned),
        'frozen_prediction_sha256': common.canonical_hash(frozen_prediction.tolist()),
        'feature_spec': spec, 'arrays_path': array_path.relative_to(common.OUTPUT).as_posix(),
        'test_selection_sha256': release['selection_sha256'] if release else None,
        'base_training_performed': False, 'calibration_performed': False,
    }
    existing = record_path.exists()
    if existing:
        record_hash = common.digest(record_path)
        record = common.read_json(record_path)
        common.require(all(record.get(key) == value for key, value in binding.items())
                       and common.digest(array_path) == record.get('arrays_sha256'),
                       'Frozen B+ feature cache binding changed')
        with np.load(array_path, allow_pickle=False) as saved:
            common.require(set(saved.files) == {'source_indices', 'features', 'predicted_xy'},
                           'Unexpected feature cache array schema')
            indices = np.array(saved['source_indices'], copy=True)
            values = np.array(saved['features'], copy=True)
            predictions = np.array(saved['predicted_xy'], copy=True)
        common.require(indices.dtype == np.dtype('int64')
                       and np.array_equal(indices, aligned['source_indices'])
                       and common.digest(array_path) == record['arrays_sha256'],
                       'Feature cache source indices changed')
    else:
        values, predictions = extractor.extract_features(member, dataset, device=device, microbatch=microbatch)
    common.require(values.dtype == np.dtype('float32')
                   and values.shape == (len(dataset), spec['feature_dimension'])
                   and np.isfinite(values).all() and predictions.dtype == np.dtype('float32'),
                   'Malformed or nonfinite B+ feature cache')
    parity = extractor.assert_prediction_parity(predictions, frozen_prediction)
    dataset._assert_final_access()
    _verify_parent(parent, prepared)
    if split == 'test':
        common.require(guard_test_selection(prepared, test_selection) == release,
                       'B+ test selection changed during feature access')
    if existing:
        common.require(common.digest(record_path) == record_hash
                       and record.get('prediction_parity') == parity,
                       'Feature cache parity evidence differs')
    else:
        common.save_arrays(array_path, source_indices=aligned['source_indices'],
                           features=values, predicted_xy=predictions)
        common.freeze_json(record_path, {**binding, 'arrays_sha256': common.digest(array_path),
                                        'prediction_parity': parity, 'completed_at_utc': common.now()})
    return values
