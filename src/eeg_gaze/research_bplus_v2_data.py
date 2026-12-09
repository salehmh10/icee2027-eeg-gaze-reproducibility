"""Read-only historical reuse and separately authorized B+ v2 feature caches.

No data access or inference occurs at import. Every test-array path first checks
the new validation release; the historical test release alone grants no access.
Missing features are extracted from frozen networks into v2 only.
"""
from __future__ import annotations

from pathlib import Path

from . import research_bplus_v2_common as common


def _hash_string(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _roster_ids(prepared):
    rows = prepared['roster']
    return [row['model_id'] if isinstance(row, dict) else row for row in rows]


def guard_test_selection(prepared, selection):
    """Hash complete, validation-only evidence before even opening a test NPZ."""
    common.require(isinstance(prepared, dict) and isinstance(selection, dict),
                   'B+ v2 test access requires an explicit frozen validation selection')
    common.require(selection.get('status') == 'frozen_from_validation',
                   'B+ v2 test access requires a frozen validation selection')
    common.verify_prepared(prepared)
    prepared_hash = common.digest(common.OUTPUT / 'prepared.json')
    selection_path = common.OUTPUT / 'selection.json'
    selection_hash = common.digest(selection_path)
    common.require(common.read_json(selection_path) == selection
                   and selection.get('prepared_sha256') == prepared_hash
                   and selection.get('test_used_for_selection', False) is False
                   and selection.get('split_used_for_selection', 'validation') == 'validation',
                   'B+ v2 selection differs from its saved validation binding')
    roster = _roster_ids(prepared)
    budgets = prepared['config']['calibration_budgets']
    model_k = selection.get('model_k')
    common.require(type(selection.get('common_k')) is int and selection['common_k'] in budgets
                   and isinstance(model_k, dict) and set(model_k) == set(roster)
                   and all(type(value) is int and value in budgets for value in model_k.values()),
                   'B+ v2 selected budgets or complete model roster differ')
    expected_methods = prepared.get('expected_methods')
    common.require(isinstance(expected_methods, dict) and set(expected_methods) == set(roster)
                   and all(isinstance(methods, list) and methods and len(methods) == len(set(methods))
                           for methods in expected_methods.values()),
                   'B+ v2 preparation lacks the complete method roster')
    expected_keys = {(model, method) for model, methods in expected_methods.items() for method in methods}
    if 'expected_job_keys' in prepared:
        common.require({tuple(key) for key in prepared['expected_job_keys']} == expected_keys,
                       'B+ v2 expected job keys disagree with registered methods')
    subjects = sorted(prepared['partitions']['validation'])
    summary_path = common.OUTPUT / 'validation_summary.json'
    summary_hash = common.digest(summary_path)
    common.require(selection.get('validation_summary_sha256') == summary_hash,
                   'B+ v2 selected validation summary changed')
    summary = common.read_json(summary_path)
    common.require(summary.get('status') == 'completed_validation'
                   and summary.get('prepared_sha256') == prepared_hash
                   and summary.get('split', 'validation') == 'validation'
                   and summary.get('test_arrays_accessed', False) is False
                   and summary.get('test_used_for_selection', False) is False,
                   'B+ v2 summary is not completed validation-only evidence')
    common.require(summary.get('subject_ids') == subjects
                   and selection.get('all_validation_subjects_used') == subjects
                   and summary.get('report_roster') == roster,
                   'B+ v2 selection must cover every validation subject and model')
    jobs = selection.get('validation_job_sha256')
    common.require(isinstance(jobs, dict) and len(jobs) == len(expected_keys)
                   and jobs == summary.get('validation_job_sha256'),
                   'B+ v2 selection lacks complete validation job evidence')
    alpha_grid = prepared['config'].get('regularization_grid')
    common.require(isinstance(alpha_grid, list) and bool(alpha_grid),
                   'B+ v2 preparation lacks a regularization grid')
    seen, arrays_evidence = set(), {}
    for relative, expected in jobs.items():
        job_path = common.output_file(relative)
        common.require(job_path.is_relative_to((common.OUTPUT / 'jobs/validation').resolve())
                       and job_path.suffix == '.json' and _hash_string(expected)
                       and common.digest(job_path) == expected,
                       'B+ v2 selected validation job changed: ' + relative)
        job = common.read_json(job_path)
        key = (job.get('model_id'), job.get('method'))
        common.require(key in expected_keys and key not in seen
                       and job.get('status') == 'completed' and job.get('split') == 'validation'
                       and job.get('prepared_sha256') == prepared_hash
                       and job.get('subjects') == subjects
                       and job.get('partition_sha256')
                       == common.canonical_hash(prepared['partitions']['validation'])
                       and job.get('ks') == budgets and job.get('alphas') == alpha_grid
                       and job.get('test_arrays_accessed', False) is False,
                       'B+ v2 release contains incomplete, duplicate or non-validation jobs')
        seen.add(key)
        arrays_path = common.output_file(job.get('arrays_path'))
        common.require(arrays_path.is_relative_to((common.OUTPUT / 'jobs/validation').resolve())
                       and arrays_path.suffix == '.npz' and _hash_string(job.get('arrays_sha256'))
                       and common.digest(arrays_path) == job['arrays_sha256'],
                       'B+ v2 selected validation job arrays changed')
        arrays_evidence[job['arrays_path']] = job['arrays_sha256']
    summary_jobs = summary.get('jobs')
    common.require(isinstance(summary_jobs, list) and len(summary_jobs) == len(expected_keys)
                   and {(job.get('model_id'), job.get('method')) for job in summary_jobs} == expected_keys
                   and seen == expected_keys, 'B+ v2 validation suite is incomplete')
    baseline_methods = prepared['config'].get('baseline_method_order', [])
    for field, individual, baseline in (
            ('common_choices', False, False), ('individual_choices', True, False),
            ('baseline_choices_common', False, True), ('baseline_choices_individual', True, True)):
        choices = selection.get(field)
        common.require(isinstance(choices, dict) and set(choices) == set(roster),
                       'B+ v2 selection lacks complete ' + field)
        for model, choice in choices.items():
            chosen_k = model_k[model] if individual else selection['common_k']
            common.require(isinstance(choice, dict) and choice.get('model_id') == model
                           and choice.get('k') == chosen_k and choice.get('method') in expected_methods[model]
                           and type(choice.get('alpha')) in (int, float) and choice['alpha'] in alpha_grid
                           and (not baseline or choice['method'] in baseline_methods),
                           'B+ v2 frozen choice disagrees with the registered budget/method/alpha')
            matching_jobs = [job for job in summary_jobs if job.get('model_id') == model
                             and job.get('method') == choice['method']]
            cells = [cell for job in matching_jobs for cell in job.get('cells', [])
                     if cell.get('k') == choice['k'] and cell.get('alpha') == choice['alpha']]
            common.require(len(cells) == 1 and choice.get('macro_rmse_mm')
                           == cells[0].get('macro', {}).get('coordinate_rmse_mm'),
                           'B+ v2 frozen choice differs from its exact validation cell')
    # Pure numerical selection over saved validation summaries, not new fitting.
    # Normalizing JSON keys makes persisted string K keys compare with in-memory
    # integer K keys without changing any numeric values or tie-breaking rules.
    import json
    from .research_bplus_v2_results import choose_validation
    recomputed = json.loads(json.dumps(choose_validation(summary_jobs, prepared), allow_nan=False))
    common.require(all(key in selection and selection[key] == value
                       for key, value in recomputed.items()),
                   'B+ v2 frozen selection differs from deterministic validation-only selection')
    common.require(common.digest(summary_path) == summary_hash
                   and common.digest(selection_path) == selection_hash,
                   'B+ v2 selection changed during release verification')
    return {'selection_sha256': selection_hash, 'validation_summary_sha256': summary_hash,
            'validation_job_sha256': dict(jobs), 'validation_arrays_sha256': arrays_evidence}


def load_prediction_cache(prepared, split, selection=None):
    """Reuse the original prediction adapter without writing any historical file."""
    from . import research_bplus_data as old_data
    common.require(split in ('validation', 'test'), 'B+ v2 accepts validation or test only')
    release = guard_test_selection(prepared, selection) if split == 'test' else None
    parents = common.verify_prepared(prepared)
    old_selection = common.read_json(common.PARENT / 'selection.json') if split == 'test' else None
    bundle = old_data.load_prediction_cache(
        parents['ab'], split, bplus_prepared=parents['bplus_v1'], test_selection=old_selection)
    old_data._check_partitions(bundle['aligned'], split, prepared)
    if split == 'test':
        common.require(guard_test_selection(prepared, selection) == release,
                       'B+ v2 selection changed during prediction reuse')
    bundle['evidence'] = {**bundle['evidence'], 'bplus_v2_test_release': release}
    return bundle


def _feature_binding(prepared, parents, split, aligned, member, frozen_prediction,
                     directory, release, historical):
    from . import research_bplus_data as old_data
    from . import research_bplus_common as old_common
    from .research_bplus_features import feature_spec
    old_selection_hash = common.digest(common.PARENT / 'selection.json') if split == 'test' else None
    owner = common.PARENT if historical else common.OUTPUT
    return {
        'schema_version': 1, 'protocol_id': old_common.PROTOCOL_ID if historical else common.PROTOCOL_ID,
        'status': 'completed', 'split': split, 'member_id': member['member_id'],
        'member_sha256': common.canonical_hash(member),
        'prepared_sha256': common.digest(owner / 'prepared.json'),
        'parent_prepared_sha256': common.digest(common.AB_PARENT / 'prepared.json'),
        'alignment_sha256': old_data._alignment_hash(aligned),
        'frozen_prediction_sha256': common.canonical_hash(frozen_prediction.tolist()),
        'feature_spec': feature_spec(member),
        'arrays_path': (directory / (common.safe_stem(member['member_id']) + '.npz')).relative_to(owner).as_posix(),
        'test_selection_sha256': old_selection_hash if historical else
                                 (release['selection_sha256'] if release else None),
        'base_training_performed': False, 'calibration_performed': False,
    }


def _read_features(record_path, array_path, binding, aligned, frozen_prediction):
    import numpy as np
    from .research_bplus_features import assert_prediction_parity
    record_hash = common.digest(record_path)
    record = common.read_json(record_path)
    common.require(all(record.get(key) == value for key, value in binding.items())
                   and common.digest(array_path) == record.get('arrays_sha256'),
                   'B+ v2 feature cache binding or arrays changed')
    with np.load(array_path, allow_pickle=False) as saved:
        common.require(set(saved.files) == {'source_indices', 'features', 'predicted_xy'},
                       'Unexpected B+ v2 feature array schema')
        indices = np.array(saved['source_indices'], copy=True)
        values = np.array(saved['features'], copy=True)
        predictions = np.array(saved['predicted_xy'], copy=True)
    common.require(indices.dtype == np.dtype('int64')
                   and np.array_equal(indices, aligned['source_indices'])
                   and values.dtype == np.dtype('float32')
                   and values.shape == (len(indices), binding['feature_spec']['feature_dimension'])
                   and np.isfinite(values).all() and predictions.dtype == np.dtype('float32'),
                   'B+ v2 feature indices, dtype or shape differ')
    parity = assert_prediction_parity(predictions, frozen_prediction)
    common.require(record.get('prediction_parity') == parity
                   and common.digest(record_path) == record_hash
                   and common.digest(array_path) == record['arrays_sha256'],
                   'B+ v2 feature parity or evidence changed while reading')
    return values


def load_features(prepared, split, bundle, member_ids, device='cuda', selection=None):
    """Reuse bound v1/v2 features; infer missing ones only on an explicit call.

    Existing caches never open raw EEG or load network weights. An incomplete
    v2 NPZ without a JSON completion record can be recomputed after a stop.
    A malformed completed cache is an error, never silently replaced.
    """
    import numpy as np
    from . import research_bplus_data as old_data
    from . import research_bplus_features as extractor
    from .research_final_data import open_final_split
    common.require(split in ('validation', 'test'), 'B+ v2 features require validation/test')
    release = guard_test_selection(prepared, selection) if split == 'test' else None
    parents = common.verify_prepared(prepared)
    aligned = bundle['aligned']
    old_data._check_alignment(aligned, len(aligned['source_indices']))
    old_data._check_partitions(aligned, split, prepared)
    members = {member['member_id']: member for member in parents['ab']['members']}
    ids = list(member_ids)
    common.require(len(ids) == len(set(ids)) and all(identity in members
                   and extractor.is_neural_member(members[identity]) for identity in ids),
                   'B+ v2 feature request contains an unknown, duplicate or non-neural member')
    if split == 'test':
        old_data.guard_test_selection(parents['bplus_v1'], common.read_json(common.PARENT / 'selection.json'))
    values_by_member, missing = {}, []
    for identity in ids:
        member = members[identity]
        frozen = np.asarray(bundle['predictions'][identity])
        common.require(frozen.dtype == np.dtype('float32') and frozen.shape == (len(aligned['source_indices']), 2)
                       and np.isfinite(frozen).all(), 'Malformed frozen neural predictions')
        stem = common.safe_stem(identity)
        old_directory = common.PARENT / 'features' / split
        new_directory = common.OUTPUT / 'features' / split
        old_record = old_directory / f'{stem}.json'
        new_record = new_directory / f'{stem}.json'
        if old_record.exists():
            relative = old_record.relative_to(common.ROOT).as_posix()
            common.require(prepared['input_sha256'].get(relative) == common.digest(old_record),
                           'B+ v2 preparation does not bind historical feature record')
            binding = _feature_binding(prepared, parents, split, aligned, member, frozen,
                                       old_directory, release, True)
            values_by_member[identity] = _read_features(old_record, old_record.with_suffix('.npz'),
                                                       binding, aligned, frozen)
        elif new_record.exists():
            binding = _feature_binding(prepared, parents, split, aligned, member, frozen,
                                       new_directory, release, False)
            values_by_member[identity] = _read_features(new_record, new_record.with_suffix('.npz'),
                                                       binding, aligned, frozen)
        else:
            missing.append(identity)
    if missing:
        # New release was checked before opening the historical guarded dataset.
        if split == 'test':
            common.require(guard_test_selection(prepared, selection) == release,
                           'B+ v2 selection changed before feature extraction')
        old_release = common.read_json(common.AB_PARENT / 'test_release.json') if split == 'test' else None
        dataset = open_final_split(parents['ab'], split, release=old_release)
        try:
            extractor._require_dataset(dataset)
            common.require(np.asarray(dataset.indices).dtype == np.dtype('int64')
                           and np.array_equal(dataset.indices, aligned['source_indices'])
                           and list(dataset.subject_ids) == aligned['subject_ids'].tolist(),
                           'B+ v2 dataset differs from the frozen feature row order')
            for number, identity in enumerate(missing, 1):
                member = members[identity]
                common.state(status='running', phase=split + '_features', active_member=identity,
                             active_number=number, total_members=len(missing))
                print(f'[{split} new feature {number}/{len(missing)}] {identity}', flush=True)
                values, predictions = extractor.extract_features(member, dataset, device=device)
                spec = extractor.feature_spec(member)
                common.require(values.dtype == np.dtype('float32')
                               and values.shape == (len(dataset), spec['feature_dimension'])
                               and np.isfinite(values).all() and predictions.dtype == np.dtype('float32'),
                               'Malformed newly extracted B+ v2 features')
                parity = extractor.assert_prediction_parity(predictions, bundle['predictions'][identity])
                dataset._assert_final_access()
                common.verify_prepared(prepared)
                if split == 'test':
                    common.require(guard_test_selection(prepared, selection) == release,
                                   'B+ v2 selection changed during feature extraction')
                directory = common.OUTPUT / 'features' / split
                binding = _feature_binding(prepared, parents, split, aligned, member,
                                           bundle['predictions'][identity], directory, release, False)
                array_path = common.output_file(binding['arrays_path'])
                common.save_arrays(array_path, source_indices=aligned['source_indices'],
                                   features=values, predicted_xy=predictions)
                common.freeze_json(array_path.with_suffix('.json'), {
                    **binding, 'arrays_sha256': common.digest(array_path), 'prediction_parity': parity,
                    'completed_at_utc': common.now()})
                values_by_member[identity] = values
        finally:
            dataset.close()
    common.verify_prepared(prepared)
    if split == 'test':
        common.require(guard_test_selection(prepared, selection) == release,
                       'B+ v2 selection changed during feature loading')
    return values_by_member
