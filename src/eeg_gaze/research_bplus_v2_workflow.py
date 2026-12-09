"""Manual-only, resumable B+ v2 calibration of frozen A/B predictors.

This module defines work; it never starts an experiment on import. All fits are
personal residual/output readouts. No optimizer, base training or backbone
update exists in this workflow. Validation selects K using every held-out
validation identity; the test branch accepts only immutable selected choices.
"""
from __future__ import annotations

import argparse
import os
import time

from .research_bplus_v2_common import (
    ROOT, CONFIG, OUTPUT, PARENT, PROTOCOL_ID, canonical_hash, checked_config,
    digest, exclusive_run, freeze_json, now, project_file, read_json, require,
    safe_stem, save_arrays, snapshot, source_hashes, state, verify_prepared,
)

TEST_POLICIES = (
    ('baseline_common', 'baseline_choices_common'),
    ('proposed_common', 'common_choices'),
    ('baseline_individual', 'baseline_choices_individual'),
    ('proposed_individual', 'individual_choices'),
)


def build_roster(parent):
    from .research_bplus_workflow import build_roster as original
    return original(parent)


def prepare():
    """Freeze exact v1 support orders, never resample or fit during preparation."""
    from . import research_bplus_common as prior
    path = OUTPUT / 'prepared.json'
    if path.exists():
        prepared = read_json(path)
        verify_prepared(prepared)
        return prepared
    config = checked_config(read_json(CONFIG))
    v1 = read_json(PARENT / 'prepared.json')
    ab = prior.verify_prepared(v1)
    for key in ('calibration_budgets', 'regularization_grid', 'support_repeats',
                'seed_ids', 'screen_center_px', 'screen_scale_px', 'pixels_per_mm',
                'expected_subjects', 'expected_counts'):
        require(config[key] == v1['config'][key],
                'Historical score reuse requires the same v1 setting: ' + key)
    require(config['inherited_output_methods'] == v1['config']['output_methods'],
            'Historical output-method definitions differ')
    closure = read_json(PARENT / 'closure.json')
    require(closure['status'] == 'B_plus_completed'
            and closure['prepared_sha256'] == digest(PARENT / 'prepared.json')
            and closure['selection_sha256'] == digest(PARENT / 'selection.json')
            and closure['test_summary_sha256'] == digest(PARENT / 'test_summary.json'),
            'Need completed unchanged B+ v1')
    from .research_bplus_v2_common import AB_PARENT
    selected = read_json(PARENT / 'selection.json')
    manifest_path = project_file(ab['data']['split_dir']) / 'split_manifest.json'
    manifest = read_json(manifest_path)
    recordings = {str(row['sample_index']): row['source_match']['recording_id']
                  for row in manifest['samples'] if row.get('status') == 'retained'
                  and row.get('split') in ('validation', 'test')}
    expected_indices = {str(i) for people in v1['partitions'].values()
                        for part in people.values() for key in ('support_indices', 'query_indices')
                        for i in part[key]}
    require(set(recordings) == expected_indices, 'Recording/source metadata differs from v1')
    inputs = [root / name for root in (PARENT, AB_PARENT)
              for name in ('prepared.json', 'closure.json', 'selection.json', 'test_summary.json')]
    inputs += [PARENT / 'validation_summary.json', manifest_path]
    inputs += sorted((PARENT / 'features').glob('*/*.json'))
    prepared = {
        'schema_version': 2, 'protocol_id': PROTOCOL_ID, 'status': 'prepared_not_fitted',
        'created_at_utc': now(), 'config': config, 'source_sha256': source_hashes(),
        'input_sha256': {f.relative_to(ROOT).as_posix(): digest(f) for f in inputs},
        'parent_prepared_sha256': digest(PARENT / 'prepared.json'),
        'partitions': v1['partitions'], 'roster': v1['roster'], 'geometry': v1['geometry'],
        'sample_recordings': recordings, 'sampling_policy': v1['sampling_policy'],
        'v1_validation_job_sha256': selected['validation_job_sha256'],
        'calibration_started': False, 'base_training_performed': False,
        'test_arrays_accessed': False, 'disclosure': config['disclosure'],
    }
    prepared['expected_methods'] = expected_methods(prepared)
    prepared['expected_job_keys'] = [[model, method] for model, methods in prepared['expected_methods'].items()
                                     for method in methods]
    snapshot(prepared)
    freeze_json(path, prepared)
    verify_prepared(prepared)
    print('PREPARED V2: exact v1 partitions/orders; no fits; 28 report rows.', flush=True)
    return prepared


def expected_methods(prepared):
    return {row['model_id']: [method for method in prepared['config']['method_order']
            if row['feature_eligible'] or not (method == 'stable_feature_ridge'
                                              or method.startswith('feature_rbf_'))]
            for row in prepared['roster']}


def method_spec(variant):
    if '_bw' in variant:
        name, bandwidth = variant.rsplit('_bw', 1)
        return name, float(bandwidth.replace('p', '.'))
    return variant, 1.0


def _positions(prepared, split, aligned):
    import numpy as np
    from .research_bplus_workflow import _positions as original
    result = original(prepared, split, aligned)
    source = aligned['source_indices']
    for subject, part in result.items():
        part['recordings'] = np.asarray([[prepared['sample_recordings'][str(int(source[i]))]
                                         for i in order] for order in part['orders']])
        require(len(set(part['recordings'].reshape(-1))) == 2,
                'Personal calibration must retain two recordings')
    return result


def _open_features(prepared, split, bundle, device, *, selection=None, member_ids=None):
    from .research_bplus_v2_data import load_features
    if member_ids is None:
        member_ids = sorted({identity for row in prepared['roster'] if row['feature_eligible']
                             for identity in row['member_ids']})
    return load_features(prepared, split, bundle, member_ids, device=device, selection=selection)


def _row_predictions(row, bundle):
    import numpy as np
    arrays = [np.asarray(bundle['predictions'][identity], dtype=np.float64)
              for identity in row['member_ids']]
    if row['mode'] == 'ensemble':
        return [np.mean(np.stack(arrays), axis=0)]
    return arrays


def _metric_vector(predicted, true, subject, prepared):
    import numpy as np
    from .research_bplus_results import METRICS
    from .research_final_metrics import score_final_prediction
    value = score_final_prediction(predicted, true, [subject] * len(true),
                                   pixels_per_mm=prepared['config']['pixels_per_mm'],
                                   geometry=prepared['geometry'])
    return np.asarray([np.nan if value[name] is None else value[name] for name in METRICS])


def _job_paths(split, row_id, method, ks, alphas):
    identity = canonical_hash({'ks': ks, 'alphas': alphas})[:16]
    directory = OUTPUT / 'jobs' / split / safe_stem(row_id)
    stem = method + '_' + identity
    return directory / (stem + '.json'), directory / (stem + '.npz')


def _read_job(path, prepared):
    import numpy as np
    from .research_bplus_v2_results import METRICS, summarize_job
    record = read_json(path)
    require(record.get('status') == 'completed'
            and record.get('prepared_sha256') == digest(OUTPUT / 'prepared.json'),
            'Completed B+ job differs from current preparation')
    split = record.get('split')
    require(split in ('validation', 'test')
            and record.get('partition_sha256') == canonical_hash(prepared['partitions'][split]),
            'Exact B+ partition/support orders differ')
    require(record['subjects'] == sorted(prepared['partitions'][split])
            and record['query_counts'] == [prepared['partitions'][split][s]['query_count']
                                          for s in record['subjects']]
            and record['support_draw_count'] == prepared['config']['support_repeats'],
            'B+ population, fixed query or repeated support count differs')
    rows = {row['model_id']: row for row in prepared['roster']}
    row = rows.get(record.get('model_id'))
    require(row is not None and all(record.get(key) == row[key]
            for key in ('mode', 'member_ids', 'seeds'))
            and record.get('method') in expected_methods(prepared)[row['model_id']]
            and record.get('metric_names') == list(METRICS),
            'B+ model members, seed roster, method or metric definition differs')
    config = prepared['config']
    if split == 'validation':
        require(record.get('ks') == config['calibration_budgets']
                and record.get('alphas') == config['regularization_grid'],
                'Validation job does not cover the complete frozen K/alpha grid')
    else:
        require(len(record.get('ks', [])) == len(record.get('alphas', [])) == 1
                and record['ks'][0] in config['calibration_budgets']
                and record['alphas'][0] in config['regularization_grid'],
                'Test job must use one frozen K/alpha choice')
    array_path = (OUTPUT / record['arrays_path']).resolve()
    require(array_path.is_relative_to((OUTPUT / 'jobs').resolve())
            and digest(array_path) == record['arrays_sha256'], 'B+ result arrays changed')
    with np.load(array_path, allow_pickle=False) as payload:
        require(set(payload.files) == {'scores', 'baseline_scores'}, 'Unknown result payload')
        summarized = summarize_job(record, payload['scores'], payload['baseline_scores'])
    return summarized, record


def _reuse_output_job(prepared, row, method):
    """Copy verified v1 output-calibration score arrays; never refit these grids."""
    import numpy as np
    from . import research_bplus_workflow as old
    config = prepared['config']
    ks, alphas = config['calibration_budgets'], config['regularization_grid']
    path, arrays = _job_paths('validation', row['model_id'], method, ks, alphas)
    if path.exists():
        return _read_job(path, prepared)[0], path
    require(not (OUTPUT / 'selection.json').exists(), 'Cannot add validation results after selection')
    prior_path, _ = old._job_paths('validation', row['model_id'], method, ks, alphas)
    relative = prior_path.relative_to(PARENT).as_posix()
    require(digest(prior_path) == prepared['v1_validation_job_sha256'][relative],
            'Original output-calibration job changed')
    _, original = old._read_job(prior_path, read_json(PARENT / 'prepared.json'))
    original_arrays = PARENT / original['arrays_path']
    record = {**original, 'schema_version': 2, 'protocol_id': PROTOCOL_ID,
              'prepared_sha256': digest(OUTPUT / 'prepared.json'),
              'partition_sha256': canonical_hash(prepared['partitions']['validation']),
              'arrays_path': arrays.relative_to(OUTPUT).as_posix(), 'elapsed_seconds': 0.0,
              'completed_at_utc': now(), 'reused_from_v1': {
                  'record_path': prior_path.relative_to(ROOT).as_posix(),
                  'record_sha256': digest(prior_path), 'arrays_sha256': digest(original_arrays),
                  'original_elapsed_seconds': original['elapsed_seconds']}}
    with np.load(original_arrays, allow_pickle=False) as payload:
        save_arrays(arrays, scores=payload['scores'], baseline_scores=payload['baseline_scores'])
    record['arrays_sha256'] = digest(arrays)
    freeze_json(path, record)
    return _read_job(path, prepared)[0], path


def _calibrate_row(prepared, row, variant, support, query, records, alphas, bundle, features):
    """One personal fit path; no query target is passed to a calibration function."""
    import numpy as np
    from .research_bplus_math import calibrate_output
    from .research_bplus_v2_math import calibrate_path
    method, bandwidth = method_spec(variant)
    targets = bundle['aligned']['targets_xy_float64']
    old_methods = prepared['config']['inherited_output_methods']
    use_features = row['feature_eligible'] and method not in [*old_methods, 'output_rbf']
    identities = row['member_ids'] if use_features else [None] * len(_row_predictions(row, bundle))
    bases = ([bundle['predictions'][identity] for identity in identities] if use_features
             else _row_predictions(row, bundle))
    corrections, weights = [], []
    for identity, base in zip(identities, bases):
        if method in old_methods:
            values = {float(alpha): calibrate_output(base[support], targets[support], base[query],
                method, alpha, screen_center=prepared['config']['screen_center_px'],
                screen_scale=prepared['config']['screen_scale_px']) for alpha in alphas}
        else:
            z = features[identity] if use_features else None
            result = calibrate_path(base[support], targets[support], base[query], method=method,
                alphas=alphas, support_features=z[support] if z is not None else None,
                query_features=z[query] if z is not None else None, recording_ids=records,
                bandwidth=bandwidth, recording_weight=prepared['config']['recording_weight'],
                feature_config=prepared['config'].get('feature_stabilization'),
                gate_regularization=prepared['config'].get('gate_regularization', 0.1),
                screen_center=prepared['config']['screen_center_px'],
                screen_scale=prepared['config']['screen_scale_px'])
            values = result['predictions']
            if method == 'gated_recording_rbf':
                weights.extend(result['metadata'].get('gate_weights', {}).values())
        corrections.append(values)
    if row['mode'] == 'ensemble' and use_features:
        corrections = [{float(a): np.mean(np.stack([c[float(a)] for c in corrections]), axis=0)
                        for a in alphas}]
    return corrections, weights


def _execute_job(prepared, split, row, method, ks, alphas, bundle, features, positions):
    import numpy as np
    from .research_bplus_v2_results import METRICS, summarize_job
    path, array_path = _job_paths(split, row['model_id'], method, ks, alphas)
    if path.exists():
        summary, record = _read_job(path, prepared)
        require(record['model_id'] == row['model_id'] and record['method'] == method
                and record['split'] == split and record['ks'] == ks and record['alphas'] == alphas,
                'Existing v2 job specification changed')
        print(f'  SKIP verified {row["model_id"]}/{method}', flush=True)
        return summary, path
    require(not (split == 'validation' and (OUTPUT / 'selection.json').exists()),
            'Cannot add validation fits after v2 selection was frozen')
    config = prepared['config']; subjects = sorted(positions); repeated = config['support_repeats']
    base_predictions = _row_predictions(row, bundle)
    targets = bundle['aligned']['targets_xy_float64']
    query_all = np.concatenate([positions[s]['query'] for s in subjects])
    query_targets_mm = targets[query_all] / config['pixels_per_mm']
    target_sst = float(np.sum((query_targets_mm - query_targets_mm.mean(axis=0)) ** 2))
    scores = np.full((len(ks), len(alphas), len(subjects), repeated,
                      len(base_predictions), len(METRICS)), np.nan, dtype=np.float64)
    baseline = np.empty((len(subjects), len(base_predictions), len(METRICS)), dtype=np.float64)
    started = time.perf_counter(); gate_weights = []
    for si, subject in enumerate(subjects):
        query = positions[subject]['query']
        for di, base in enumerate(base_predictions):
            baseline[si, di] = _metric_vector(base[query], targets[query], subject, prepared)
        for repeat in range(repeated):
            state(status='running', phase=split + '_calibration', active_model=row['model_id'],
                  active_method=method, active_subject=subject, active_repeat=repeat + 1)
            print(f'  {row["model_id"]}/{method} {subject} draw {repeat+1}/{repeated}', flush=True)
            for ki, k in enumerate(ks):
                support = positions[subject]['orders'][repeat, :k]
                records = positions[subject]['recordings'][repeat, :k]
                require(len(support) == k, 'Insufficient personal support budget')
                corrected, weights = _calibrate_row(prepared, row, method, support, query,
                                                    records, alphas, bundle, features)
                gate_weights.extend(weights)
                require(len(corrected) == len(base_predictions), 'Family/ensemble score count differs')
                for di, values in enumerate(corrected):
                    for ai, alpha in enumerate(alphas):
                        scores[ki, ai, si, repeat, di] = _metric_vector(
                            values[float(alpha)], targets[query], subject, prepared)
    record = {'schema_version': 2, 'protocol_id': PROTOCOL_ID, 'status': 'completed',
        'prepared_sha256': digest(OUTPUT / 'prepared.json'), 'split': split,
        'partition_sha256': canonical_hash(prepared['partitions'][split]),
        'model_id': row['model_id'], 'mode': row['mode'], 'member_ids': row['member_ids'],
        'method': method, 'ks': ks, 'alphas': alphas, 'subjects': subjects, 'seeds': row['seeds'],
        'support_draw_count': repeated, 'query_counts': [len(positions[s]['query']) for s in subjects],
        'pooled_target_sst_mm2': target_sst, 'metric_names': list(METRICS),
        'elapsed_seconds': time.perf_counter() - started, 'completed_at_utc': now(),
        'arrays_path': array_path.relative_to(OUTPUT).as_posix(),
        'base_training_performed': False, 'backbone_updated': False, 'test_used_for_selection': False,
        'gate_statistics': ({'count': len(gate_weights), 'mean': float(np.mean(gate_weights)),
            'minimum': float(np.min(gate_weights)), 'maximum': float(np.max(gate_weights)),
            'zero_fraction': float(np.mean(np.asarray(gate_weights) == 0))} if gate_weights else None)}
    summarized = summarize_job(record, scores, baseline)
    save_arrays(array_path, scores=scores, baseline_scores=baseline)
    record['arrays_sha256'] = digest(array_path)
    freeze_json(path, record)
    return summarized, path


def _verify_summary(prepared):
    summary = read_json(OUTPUT / 'validation_summary.json')
    require(summary['status'] == 'completed_validation'
            and summary['prepared_sha256'] == digest(OUTPUT / 'prepared.json')
            and summary['report_roster'] == [r['model_id'] for r in prepared['roster']]
            and summary['subject_ids'] == sorted(prepared['partitions']['validation'])
            and summary.get('test_used_for_selection') is False
            and summary.get('test_arrays_accessed') is False,
            'B+ validation summary differs')
    rebuilt = {}
    for relative, expected in summary['validation_job_sha256'].items():
        path = (OUTPUT / relative).resolve()
        require(path.is_relative_to((OUTPUT / 'jobs' / 'validation').resolve())
                and digest(path) == expected, 'Validation job evidence changed')
        job, _ = _read_job(path, prepared)
        key = (job['model_id'], job['method'])
        require(key not in rebuilt, 'Duplicate completed validation job')
        rebuilt[key] = job
    published = {(job['model_id'], job['method']): job for job in summary['jobs']}
    require(len(published) == len(summary['jobs']) and published == rebuilt,
            'Validation summary does not reproduce its bound numerical jobs')
    return summary


def validation(prepared, *, device='cuda'):
    verify_prepared(prepared)
    if (OUTPUT / 'validation_summary.json').exists():
        return _verify_summary(prepared)
    require(not (OUTPUT / 'selection.json').exists(), 'Validation cannot restart after selection')
    from .research_bplus_v2_data import load_prediction_cache
    jobs, evidence = [], {}
    config = prepared['config']
    # Identical historical output corrections are evidence, not another fit.
    for row in prepared['roster']:
        for method in config['inherited_output_methods']:
            summary, path = _reuse_output_job(prepared, row, method)
            jobs.append(summary)
            evidence[path.relative_to(OUTPUT).as_posix()] = digest(path)
    bundle = load_prediction_cache(prepared, 'validation')
    positions = _positions(prepared, 'validation', bundle['aligned'])
    features = _open_features(prepared, 'validation', bundle, device)
    variants = expected_methods(prepared)
    total = sum(map(len, variants.values()))
    print(f'VALIDATION: {len(jobs)}/{total} historical jobs verified; '
          f'{total-len(jobs)} new or resumable jobs remain.', flush=True)
    for row in prepared['roster']:
        for method in variants[row['model_id']]:
            if method in config['inherited_output_methods']:
                continue
            print(f'[validation {len(jobs)+1}/{total}] {row["model_id"]}/{method}', flush=True)
            summary, path = _execute_job(prepared, 'validation', row, method,
                config['calibration_budgets'], config['regularization_grid'], bundle, features, positions)
            jobs.append(summary)
            evidence[path.relative_to(OUTPUT).as_posix()] = digest(path)
    # Completeness is checked before publishing a completed validation summary.
    from .research_bplus_v2_results import choose_validation
    choose_validation(jobs, prepared)
    verify_prepared(prepared)
    result = {'schema_version': 2, 'protocol_id': PROTOCOL_ID, 'status': 'completed_validation',
              'prepared_sha256': digest(OUTPUT / 'prepared.json'), 'jobs': jobs,
              'validation_job_sha256': evidence,
              'report_roster': [r['model_id'] for r in prepared['roster']],
              'subject_ids': sorted(positions), 'completed_at_utc': now(),
              'test_used_for_selection': False, 'test_arrays_accessed': False,
              'base_training_performed': False, 'disclosure': config['disclosure']}
    freeze_json(OUTPUT / 'validation_summary.json', result)
    state(status='validation_completed', phase='validation')
    return result


def freeze_selection(prepared):
    verify_prepared(prepared)
    summary = _verify_summary(prepared)
    from .research_bplus_v2_results import choose_validation
    selected = choose_validation(summary['jobs'], prepared)
    result = {'schema_version': 2, 'protocol_id': PROTOCOL_ID, 'status': 'frozen_from_validation',
              'prepared_sha256': digest(OUTPUT / 'prepared.json'),
              'validation_summary_sha256': digest(OUTPUT / 'validation_summary.json'),
              'validation_job_sha256': summary['validation_job_sha256'],
              'test_used_for_selection': False, 'all_validation_subjects_used': summary['subject_ids'],
              'disclosure': prepared['config']['disclosure'], **selected}
    # Canonicalize integer-keyed curves before comparing with an existing JSON.
    import json
    result = json.loads(json.dumps(result, allow_nan=False))
    freeze_json(OUTPUT / 'selection.json', result)
    print(f'FROZEN validation-only common K = {result["common_k"]}', flush=True)
    return result


def _find_selected_cell(summary, choice):
    candidates = [cell for cell in summary['cells'] if cell['k'] == choice['k']
                  and cell['alpha'] == choice['alpha']]
    require(len(candidates) == 1, 'Selected calibration result missing or duplicated')
    return candidates[0]


def _verify_test_summary(prepared, selection, saved):
    """Rebuild every selected table from verified jobs, including on resume."""
    require(saved['status'] == 'completed_test'
            and saved['selection_sha256'] == digest(OUTPUT / 'selection.json')
            and saved['prepared_sha256'] == digest(OUTPUT / 'prepared.json')
            and saved['common_k'] == selection['common_k']
            and saved['subject_ids'] == sorted(prepared['partitions']['test'])
            and saved.get('test_used_for_selection') is False,
            'Test summary binding or population differs')
    tables, evidence, jobs = {label: [] for label, _ in TEST_POLICIES}, {}, {}
    for row in prepared['roster']:
        for label, choice_name in TEST_POLICIES:
            choice = selection[choice_name][row['model_id']]
            require(choice['k'] == (selection['common_k'] if label.endswith('_common')
                                   else selection['model_k'][row['model_id']]), 'Frozen budget mismatch')
            path, _ = _job_paths('test', row['model_id'], choice['method'],
                                 [choice['k']], [choice['alpha']])
            relative = path.relative_to(OUTPUT).as_posix()
            expected = saved['test_job_sha256'].get(relative)
            require(expected is not None and digest(path) == expected, 'Selected test job changed or missing')
            if relative not in jobs:
                result, record = _read_job(path, prepared)
                require(record['split'] == 'test' and record['model_id'] == row['model_id']
                        and record['method'] == choice['method']
                        and record['ks'] == [choice['k']] and record['alphas'] == [choice['alpha']],
                        'Test job differs from frozen validation choice')
                jobs[relative] = result
            result = jobs[relative]
            evidence[relative] = expected
            tables[label].append({'model_id': row['model_id'], 'selected_on': 'validation',
                'k': choice['k'], 'method': choice['method'], 'alpha': choice['alpha'],
                'baseline': result['baseline'], 'result': _find_selected_cell(result, choice)})
    require(saved['test_job_sha256'] == evidence and saved['tables'] == tables,
            'Test summary does not reproduce its complete selected numerical jobs')
    return saved


def _close_test():
    freeze_json(OUTPUT / 'closure.json', {'status': 'B_plus_v2_completed',
        'prepared_sha256': digest(OUTPUT / 'prepared.json'),
        'selection_sha256': digest(OUTPUT / 'selection.json'),
        'test_summary_sha256': digest(OUTPUT / 'test_summary.json'),
        'base_training_performed': False, 'backbone_updated': False,
        'original_A_B_unchanged': True, 'original_B_plus_v1_unchanged': True})
    state(status='finished', phase='B_plus_v2_completed')


def evaluate_test(prepared, selection, *, device='cuda', open_test=False):
    require(open_test is True, 'B+ test evaluation requires an explicit --open-test command')
    from .research_bplus_v2_data import guard_test_selection, load_prediction_cache
    verify_prepared(prepared)
    guard_test_selection(prepared, selection)
    path = OUTPUT / 'test_summary.json'
    if path.exists():
        saved = _verify_test_summary(prepared, selection, read_json(path))
        _close_test()
        return saved
    bundle = load_prediction_cache(prepared, 'test', selection=selection)
    positions = _positions(prepared, 'test', bundle['aligned'])
    choices = [selection[name][row['model_id']] for row in prepared['roster']
               for _, name in TEST_POLICIES]
    feature_rows = {c['model_id'] for c in choices
                    if method_spec(c['method'])[0] not in
                    [*prepared['config']['inherited_output_methods'], 'output_rbf']}
    feature_ids = {m for row in prepared['roster'] if row['feature_eligible']
                   and row['model_id'] in feature_rows for m in row['member_ids']}
    features = (_open_features(prepared, 'test', bundle, device, selection=selection,
                               member_ids=feature_ids)
                if feature_ids else {})
    tables, evidence = {label: [] for label, _ in TEST_POLICIES}, {}
    for row in prepared['roster']:
        for label, choice_name in TEST_POLICIES:
            choice = selection[choice_name][row['model_id']]
            require(choice['k'] == (selection['common_k'] if label.endswith('_common')
                                   else selection['model_k'][row['model_id']]), 'Frozen budget mismatch')
            result, job_path = _execute_job(prepared, 'test', row, choice['method'],
                [choice['k']], [choice['alpha']], bundle, features, positions)
            evidence[job_path.relative_to(OUTPUT).as_posix()] = digest(job_path)
            tables[label].append({'model_id': row['model_id'], 'selected_on': 'validation',
                                  'k': choice['k'], 'method': choice['method'], 'alpha': choice['alpha'],
                                  'baseline': result['baseline'], 'result': _find_selected_cell(result, choice)})
    guard_test_selection(prepared, selection)
    result = {'schema_version': 2, 'protocol_id': PROTOCOL_ID, 'status': 'completed_test',
              'prepared_sha256': digest(OUTPUT / 'prepared.json'),
              'selection_sha256': digest(OUTPUT / 'selection.json'), 'test_job_sha256': evidence,
              'common_k': selection['common_k'], 'tables': tables,
              'test_used_for_selection': False, 'base_training_performed': False,
              'subject_ids': sorted(positions), 'completed_at_utc': now(),
              'disclosure': prepared['config']['disclosure']}
    freeze_json(path, result)
    _verify_test_summary(prepared, selection, result)
    _close_test()
    return result


def export_reports(prepared, selection, test=None):
    """Derived UTF-8 CSVs; no fits and no effect on frozen selection."""
    from .research_bplus_v2_results import export_reports as export
    summary = _verify_summary(prepared)
    return export(summary, selection, test, OUTPUT / 'reports')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manual-run', action='store_true', help='Explicitly authorize the requested phase')
    parser.add_argument('--phase', choices=('prepare','validation','select','test','all'), required=True)
    parser.add_argument('--open-test', action='store_true', help='Allow only the previously frozen B+ test choices')
    parser.add_argument('--device', choices=('cuda',), default='cuda',
                        help='The complete frozen 55-checkpoint feature roster requires original CUDA replay')
    args = parser.parse_args(argv)
    require(args.manual_run, 'No work started: this B+ script requires --manual-run')
    require(args.phase not in ('test','all') or args.open_test,
            'No work started: test/all require --open-test')
    config = checked_config(read_json(CONFIG))
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(config['cpu_threads'])
    with exclusive_run():
        try:
            prepared = prepare()
            if args.phase == 'prepare':
                return 0
            if args.phase in ('validation','all'):
                validation(prepared, device=args.device)
            if args.phase in ('validation','select','test','all'):
                selection = freeze_selection(prepared)
            test = None
            if args.phase in ('test','all'):
                test = evaluate_test(prepared, selection, device=args.device, open_test=args.open_test)
            export_reports(prepared, selection, test)
            print(f'COMPLETE: {args.phase}; verified results and reports in {OUTPUT}', flush=True)
            return 0
        except KeyboardInterrupt:
            state(status='interrupted', resume='Repeat the same command; completed hash-verified jobs are reused.')
            print('STOPPED. Completed jobs are preserved. Repeat the same manual command to resume.', flush=True)
            return 130
        except Exception as error:
            state(status='failed', error_type=type(error).__name__, error=str(error))
            raise
