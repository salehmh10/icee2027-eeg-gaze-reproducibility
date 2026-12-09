"""Read-only historical reuse and separately authorized B+ v3 feature caches.

No data access or inference occurs at import. Every test-array path first checks
the new validation release; the historical test release alone grants no access.
Missing features fail closed; v3 performs no extraction or historical writes.
"""
from __future__ import annotations

from pathlib import Path

from . import research_bplus_v3_common as common


def _hash_string(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _roster_ids(prepared):
    rows = prepared['roster']
    return [row['model_id'] if isinstance(row, dict) else row for row in rows]


def guard_test_selection(prepared, selection):
    """Hash complete, validation-only evidence before even opening a test NPZ."""
    common.require(isinstance(prepared, dict) and isinstance(selection, dict),
                   'B+ v3 test access requires an explicit frozen validation selection')
    common.require(selection.get('status') == 'frozen_from_validation',
                   'B+ v3 test access requires a frozen validation selection')
    common.verify_prepared(prepared)
    prepared_hash = common.digest(common.OUTPUT / 'prepared.json')
    selection_path = common.OUTPUT / 'selection.json'
    selection_hash = common.digest(selection_path)
    common.require(common.read_json(selection_path) == selection
                   and selection.get('prepared_sha256') == prepared_hash
                   and selection.get('test_used_for_selection', False) is False
                   and selection.get('split_used_for_selection', 'validation') == 'validation',
                   'B+ v3 selection differs from its saved validation binding')
    roster = _roster_ids(prepared)
    budgets = prepared['config']['calibration_budgets']
    model_k = selection.get('model_k')
    common.require(type(selection.get('common_k')) is int and selection['common_k'] in budgets
                   and isinstance(model_k, dict) and set(model_k) == set(roster)
                   and all(type(value) is int and value in budgets for value in model_k.values()),
                   'B+ v3 selected budgets or complete model roster differ')
    expected_methods = prepared.get('expected_methods')
    common.require(isinstance(expected_methods, dict) and set(expected_methods) == set(roster)
                   and all(isinstance(methods, list) and methods and len(methods) == len(set(methods))
                           for methods in expected_methods.values()),
                   'B+ v3 preparation lacks the complete method roster')
    expected_keys = {(model, method) for model, methods in expected_methods.items() for method in methods}
    if 'expected_job_keys' in prepared:
        common.require({tuple(key) for key in prepared['expected_job_keys']} == expected_keys,
                       'B+ v3 expected job keys disagree with registered methods')
    subjects = sorted(prepared['partitions']['validation'])
    expected_query_counts = [[d['query_count'] for d in prepared['partitions']['validation'][s]['draws']]
                             for s in subjects]
    summary_path = common.OUTPUT / 'validation_summary.json'
    summary_hash = common.digest(summary_path)
    common.require(selection.get('validation_summary_sha256') == summary_hash,
                   'B+ v3 selected validation summary changed')
    summary = common.read_json(summary_path)
    common.require(summary.get('status') == 'completed_validation'
                   and summary.get('prepared_sha256') == prepared_hash
                   and summary.get('split', 'validation') == 'validation'
                   and summary.get('test_arrays_accessed', False) is False
                   and summary.get('test_used_for_selection', False) is False,
                   'B+ v3 summary is not completed validation-only evidence')
    common.require(summary.get('subject_ids') == subjects
                   and selection.get('all_validation_subjects_used') == subjects
                   and summary.get('report_roster') == roster,
                   'B+ v3 selection must cover every validation subject and model')
    jobs = selection.get('validation_job_sha256')
    common.require(isinstance(jobs, dict) and len(jobs) == len(expected_keys)
                   and jobs == summary.get('validation_job_sha256'),
                   'B+ v3 selection lacks complete validation job evidence')
    alpha_grid = prepared['config'].get('regularization_grid')
    common.require(isinstance(alpha_grid, list) and bool(alpha_grid),
                   'B+ v3 preparation lacks a regularization grid')
    seen, arrays_evidence = set(), {}
    for relative, expected in jobs.items():
        job_path = common.output_file(relative)
        common.require(job_path.is_relative_to((common.OUTPUT / 'jobs/validation').resolve())
                       and job_path.suffix == '.json' and _hash_string(expected)
                       and common.digest(job_path) == expected,
                       'B+ v3 selected validation job changed: ' + relative)
        job = common.read_json(job_path)
        key = (job.get('model_id'), job.get('method'))
        common.require(key in expected_keys and key not in seen
                       and job.get('status') == 'completed' and job.get('split') == 'validation'
                       and job.get('prepared_sha256') == prepared_hash
                       and job.get('subjects') == subjects
                       and job.get('partition_sha256')
                       == common.canonical_hash(prepared['partitions']['validation'])
                       and job.get('ks') == budgets and job.get('alphas') == alpha_grid
                       and job.get('query_counts_per_draw') == expected_query_counts
                       and job.get('support_draw_count') == prepared['config']['support_repeats']
                       and job.get('test_arrays_accessed', False) is False,
                       'B+ v3 release contains incomplete, duplicate or non-validation jobs')
        seen.add(key)
        arrays_path = common.output_file(job.get('arrays_path'))
        common.require(arrays_path.is_relative_to((common.OUTPUT / 'jobs/validation').resolve())
                       and arrays_path.suffix == '.npz' and _hash_string(job.get('arrays_sha256'))
                       and common.digest(arrays_path) == job['arrays_sha256'],
                       'B+ v3 selected validation job arrays changed')
        arrays_evidence[job['arrays_path']] = job['arrays_sha256']
    summary_jobs = summary.get('jobs')
    common.require(isinstance(summary_jobs, list) and len(summary_jobs) == len(expected_keys)
                   and {(job.get('model_id'), job.get('method')) for job in summary_jobs} == expected_keys
                   and seen == expected_keys, 'B+ v3 validation suite is incomplete')
    baseline_methods = prepared['config'].get('baseline_method_order', [])
    for field, individual, baseline in (
            ('common_choices', False, False), ('individual_choices', True, False),
            ('baseline_choices_common', False, True), ('baseline_choices_individual', True, True)):
        choices = selection.get(field)
        common.require(isinstance(choices, dict) and set(choices) == set(roster),
                       'B+ v3 selection lacks complete ' + field)
        for model, choice in choices.items():
            chosen_k = model_k[model] if individual else selection['common_k']
            common.require(isinstance(choice, dict) and choice.get('model_id') == model
                           and choice.get('k') == chosen_k and choice.get('method') in expected_methods[model]
                           and type(choice.get('alpha')) in (int, float) and choice['alpha'] in alpha_grid
                           and (not baseline or choice['method'] in baseline_methods),
                           'B+ v3 frozen choice disagrees with the registered budget/method/alpha')
            matching_jobs = [job for job in summary_jobs if job.get('model_id') == model
                             and job.get('method') == choice['method']]
            cells = [cell for job in matching_jobs for cell in job.get('cells', [])
                     if cell.get('k') == choice['k'] and cell.get('alpha') == choice['alpha']]
            common.require(len(cells) == 1 and choice.get('macro_rmse_mm')
                           == cells[0].get('macro', {}).get('coordinate_rmse_mm'),
                           'B+ v3 frozen choice differs from its exact validation cell')
    # Pure numerical selection over saved validation summaries, not new fitting.
    # Normalizing JSON keys makes persisted string K keys compare with in-memory
    # integer K keys without changing any numeric values or tie-breaking rules.
    import json
    from .research_bplus_v3_results import choose_validation
    recomputed = json.loads(json.dumps(choose_validation(summary_jobs, prepared), allow_nan=False))
    common.require(all(key in selection and selection[key] == value
                       for key, value in recomputed.items()),
                   'B+ v3 frozen selection differs from deterministic validation-only selection')
    common.require(common.digest(summary_path) == summary_hash
                   and common.digest(selection_path) == selection_hash,
                   'B+ v3 selection changed during release verification')
    return {'selection_sha256': selection_hash, 'validation_summary_sha256': summary_hash,
            'validation_job_sha256': dict(jobs), 'validation_arrays_sha256': arrays_evidence}



def _check_partitions(aligned, split, prepared):
    from .research_bplus_data import _check_alignment
    _check_alignment(aligned, len(aligned['source_indices']))
    lookup = {}
    for subject, part in prepared['partitions'][split].items():
        for index in part['all_indices']:
            common.require(index not in lookup, 'V3 retained sample assigned twice')
            lookup[index] = subject
    common.require(aligned['source_indices'].tolist() == sorted(lookup)
        and aligned['subject_ids'].tolist() == [lookup[i] for i in sorted(lookup)],
        'Frozen prediction rows differ from the full v3 retained universe')


def load_prediction_cache(prepared, split, selection=None):
    """Reuse frozen full-split predictions after the separate v3 test gate."""
    from . import research_bplus_v2_data as prior
    common.require(split in ('validation', 'test'), 'V3 accepts validation/test only')
    release = guard_test_selection(prepared, selection) if split == 'test' else None
    parents = common.verify_prepared(prepared)
    old_selection = common.read_json(common.PARENT / 'selection.json') if split == 'test' else None
    bundle = prior.load_prediction_cache(parents['v2'], split, selection=old_selection)
    _check_partitions(bundle['aligned'], split, prepared)
    if split == 'test':
        common.require(guard_test_selection(prepared, selection) == release,
                       'V3 selection changed during prediction reuse')
    bundle['evidence'] = {**bundle['evidence'], 'bplus_v3_test_release': release}
    return bundle


def load_features(prepared, split, bundle, member_ids, device=None, selection=None):
    """Read completed v1/v2 feature caches only; no extraction or historical writes.

    Both historical stages must already be closed. A missing cache is an error,
    never a reason to open EEG, instantiate a network or write into a parent.
    """
    import numpy as np
    from . import research_bplus_v2_data as prior
    from .research_bplus_features import is_neural_member
    common.require(split in ('validation', 'test'), 'V3 accepts validation/test only')
    release = guard_test_selection(prepared, selection) if split == 'test' else None
    parents = common.verify_prepared(prepared)
    aligned = bundle['aligned']
    _check_partitions(aligned, split, prepared)
    members = {m['member_id']: m for m in parents['ab']['members']}
    ids = list(member_ids)
    common.require(len(ids) == len(set(ids)) and all(m in members
        and is_neural_member(members[m]) for m in ids), 'Unknown or duplicate neural feature member')
    old_selection = common.read_json(common.PARENT / 'selection.json') if split == 'test' else None
    old_release = prior.guard_test_selection(parents['v2'], old_selection) if split == 'test' else None
    values = {}
    for identity in ids:
        frozen = np.asarray(bundle['predictions'][identity])
        common.require(frozen.dtype == np.dtype('float32')
            and frozen.shape == (len(aligned['source_indices']), 2) and np.isfinite(frozen).all(),
            'Malformed frozen neural predictions')
        stem = common.safe_stem(identity)
        old_directory = common.V1_PARENT / 'features' / split
        directory = old_directory if (old_directory / (stem + '.json')).exists() else common.PARENT / 'features' / split
        record_path = directory / (stem + '.json')
        array_path = record_path.with_suffix('.npz')
        common.require(record_path.exists() and array_path.exists(),
            'Missing completed frozen feature cache; v3 never infers missing features: ' + identity)
        common.require(prepared['input_sha256'].get(record_path.relative_to(common.ROOT).as_posix())
            == common.digest(record_path), 'V3 does not bind this historical feature record')
        binding = prior._feature_binding(parents['v2'], parents, split, aligned, members[identity],
            frozen, directory, old_release, directory == old_directory)
        values[identity] = prior._read_features(record_path, array_path, binding, aligned, frozen)
    common.verify_prepared(prepared)
    if split == 'test':
        common.require(guard_test_selection(prepared, selection) == release,
                       'V3 selection changed during feature reuse')
    return values
