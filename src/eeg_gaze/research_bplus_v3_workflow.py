"""Manual-only, resumable B+ v3 calibration of frozen A/B predictors.

This module defines work; it never starts an experiment on import. All fits are
personal residual/output readouts. No optimizer, base training or backbone
update exists in this workflow. K=200 is fixed. Validation selects calibration
settings using every held-out identity; test accepts only immutable choices.
"""
from __future__ import annotations

import argparse
import os
import time

from .research_bplus_v3_common import (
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
    """Explicit metadata-only preparation; never invoked by import or tests on real data."""
    from .research_bplus_v2_common import verify_prepared as verify_v2
    from .research_bplus_v3_common import AB_PARENT, V1_PARENT
    from .research_bplus_v3_sampling import build_partitions
    path = OUTPUT / 'prepared.json'
    if path.exists():
        prepared = read_json(path)
        verify_prepared(prepared)
        return prepared
    config = checked_config(read_json(CONFIG))
    parent = read_json(PARENT / 'prepared.json')
    parents = verify_v2(parent)
    for key in ('regularization_grid', 'support_repeats', 'seed_ids', 'screen_center_px',
                'screen_scale_px', 'pixels_per_mm', 'expected_subjects', 'expected_counts',
                'method_order', 'baseline_method_order', 'feature_stabilization',
                'gate_regularization', 'recording_weight'):
        require(config[key] == parent['config'][key], 'V3 must preserve v2 methods/settings: ' + key)
    require(config['output_methods'] == parent['config']['inherited_output_methods'],
            'V3 output calibration methods differ from v2')
    directory = project_file(parents['ab']['data']['split_dir'])
    manifest_path, records_path = directory / 'split_manifest.json', directory / 'source_records.json'
    partitions = build_partitions(read_json(manifest_path), read_json(records_path),
        repeats=config['support_repeats'], seed=config['sampling_seed'], budget=200)
    inputs = [root / name for root in (PARENT, V1_PARENT, AB_PARENT)
              for name in ('prepared.json', 'closure.json', 'selection.json', 'test_summary.json')]
    inputs += [PARENT / 'validation_summary.json', manifest_path, records_path]
    inputs += [f for root in (V1_PARENT, PARENT) for f in sorted((root / 'features').glob('*/*.json'))]
    prepared = {
        'schema_version': 3, 'protocol_id': PROTOCOL_ID, 'status': 'prepared_not_fitted',
        'created_at_utc': now(), 'config': config, 'source_sha256': source_hashes(),
        'input_sha256': {f.relative_to(ROOT).as_posix(): digest(f) for f in inputs},
        'parent_prepared_sha256': digest(PARENT / 'prepared.json'),
        'partitions': partitions, 'roster': parent['roster'], 'geometry': parent['geometry'],
        'sampling_policy': config['partition_policy'],
        'calibration_started': False, 'base_training_performed': False,
        'test_arrays_accessed': False, 'disclosure': config['disclosure'],
    }
    prepared['expected_methods'] = expected_methods(prepared)
    prepared['expected_job_keys'] = [[model, method] for model, methods in prepared['expected_methods'].items()
                                     for method in methods]
    snapshot(prepared)
    freeze_json(path, prepared)
    verify_prepared(prepared)
    print('PREPARED V3: K=200, all available recordings, ten shared purged splits; no fits.', flush=True)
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
    lookup = {int(index): i for i, index in enumerate(aligned['source_indices'])}
    require(len(lookup) == len(aligned['source_indices']), 'Duplicate cached source indices')
    result = {}
    for subject, part in prepared['partitions'][split].items():
        draws = []
        for draw in part['draws']:
            support = np.asarray([lookup[i] for i in draw['support_indices']], dtype=np.int64)
            query = np.asarray([lookup[i] for i in draw['query_indices']], dtype=np.int64)
            require(len(support) == 200 and len(query) > 0 and not set(support) & set(query),
                    'V3 support/query overlap or incorrect support budget')
            require(all(aligned['subject_ids'][support] == subject)
                    and all(aligned['subject_ids'][query] == subject), 'V3 subject/source alignment differs')
            records = np.asarray([part['sample_recordings'][str(i)] for i in draw['support_indices']])
            require(set(records) == set(part['recording_order']), 'V3 support omits a recording')
            draws.append({'support': support, 'query': query, 'recordings': records,
                          'excluded_count': len(draw['excluded_indices'])})
        result[subject] = {'draws': draws}
    return result


def _open_features(prepared, split, bundle, device, *, selection=None, member_ids=None):
    from .research_bplus_v3_data import load_features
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
    from .research_bplus_v3_results import METRICS, summarize_job
    record = read_json(path)
    require(record.get('status') == 'completed'
            and record.get('prepared_sha256') == digest(OUTPUT / 'prepared.json'),
            'Completed B+ job differs from current preparation')
    split = record.get('split')
    require(split in ('validation', 'test')
            and record.get('partition_sha256') == canonical_hash(prepared['partitions'][split]),
            'Exact B+ partition/support orders differ')
    require(record['subjects'] == sorted(prepared['partitions'][split])
            and record['query_counts_per_draw'] == [
                [d['query_count'] for d in prepared['partitions'][split][s]['draws']]
                for s in record['subjects']]
            and record['support_draw_count'] == prepared['config']['support_repeats'],
            'B+ population, per-draw query or repeated support count differs')
    rows = {row['model_id']: row for row in prepared['roster']}
    row = rows.get(record.get('model_id'))
    require(row is not None and all(record.get(key) == row[key]
            for key in ('mode', 'member_ids', 'seeds'))
            and record.get('method') in expected_methods(prepared)[row['model_id']]
            and record.get('metric_names') == list(METRICS)
            and record.get('uncalibrated_evaluation_performed') is False,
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
        require(set(payload.files) == {'scores'}, 'Only calibrated v3 scores may be stored')
        summarized = summarize_job(record, payload['scores'])
    return summarized, record



def _calibrate_row(prepared, row, variant, support, query, records, alphas, bundle, features):
    """One personal fit path; no query target is passed to a calibration function."""
    import numpy as np
    from .research_bplus_math import calibrate_output
    from .research_bplus_v3_math import calibrate_path
    method, bandwidth = method_spec(variant)
    targets = bundle['aligned']['targets_xy_float64']
    old_methods = prepared['config']['output_methods']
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
    from .research_bplus_v3_results import METRICS, summarize_job
    path, array_path = _job_paths(split, row['model_id'], method, ks, alphas)
    if path.exists():
        summary, record = _read_job(path, prepared)
        require(record['model_id'] == row['model_id'] and record['method'] == method
                and record['split'] == split and record['ks'] == ks and record['alphas'] == alphas,
                'Existing v3 job specification changed')
        print(f'  SKIP verified {row["model_id"]}/{method}', flush=True)
        return summary, path
    require(not (split == 'validation' and (OUTPUT / 'selection.json').exists()),
            'Cannot add validation fits after v3 selection was frozen')
    config = prepared['config']; subjects = sorted(positions); repeated = config['support_repeats']
    base_predictions = _row_predictions(row, bundle)
    targets = bundle['aligned']['targets_xy_float64']
    require(ks == [200], 'V3 fits only the prespecified K=200 budget')
    counts = [[len(d['query']) for d in positions[s]['draws']] for s in subjects]
    excluded = [[d['excluded_count'] for d in positions[s]['draws']] for s in subjects]
    target_sst = []
    for repeat in range(repeated):
        query_all = np.concatenate([positions[s]['draws'][repeat]['query'] for s in subjects])
        query_targets_mm = targets[query_all] / config['pixels_per_mm']
        target_sst.append(float(np.sum((query_targets_mm - query_targets_mm.mean(axis=0)) ** 2)))
    scores = np.full((len(ks), len(alphas), len(subjects), repeated,
                      len(base_predictions), len(METRICS)), np.nan, dtype=np.float64)
    started = time.perf_counter(); gate_weights = []
    for si, subject in enumerate(subjects):
        for repeat in range(repeated):
            draw = positions[subject]['draws'][repeat]
            query = draw['query']
            state(status='running', phase=split + '_calibration', active_model=row['model_id'],
                  active_method=method, active_subject=subject, active_repeat=repeat + 1)
            print(f'  {row["model_id"]}/{method} {subject} draw {repeat+1}/{repeated}', flush=True)
            for ki, k in enumerate(ks):
                support = draw['support']
                records = draw['recordings']
                require(len(support) == k, 'Insufficient personal support budget')
                corrected, weights = _calibrate_row(prepared, row, method, support, query,
                                                    records, alphas, bundle, features)
                gate_weights.extend(weights)
                require(len(corrected) == len(base_predictions), 'Family/ensemble score count differs')
                for di, values in enumerate(corrected):
                    for ai, alpha in enumerate(alphas):
                        scores[ki, ai, si, repeat, di] = _metric_vector(
                            values[float(alpha)], targets[query], subject, prepared)
    record = {'schema_version': 3, 'protocol_id': PROTOCOL_ID, 'status': 'completed',
        'prepared_sha256': digest(OUTPUT / 'prepared.json'), 'split': split,
        'partition_sha256': canonical_hash(prepared['partitions'][split]),
        'model_id': row['model_id'], 'mode': row['mode'], 'member_ids': row['member_ids'],
        'method': method, 'ks': ks, 'alphas': alphas, 'subjects': subjects, 'seeds': row['seeds'],
        'support_draw_count': repeated, 'query_counts_per_draw': counts,
        'excluded_counts_per_draw': excluded,
        'support_counts_per_draw': [[200] * repeated for _ in subjects],
        'pooled_target_sst_mm2_per_draw': target_sst, 'metric_names': list(METRICS),
        'elapsed_seconds': time.perf_counter() - started, 'completed_at_utc': now(),
        'arrays_path': array_path.relative_to(OUTPUT).as_posix(),
        'base_training_performed': False, 'backbone_updated': False, 'test_used_for_selection': False,
        'uncalibrated_evaluation_performed': False,
        'gate_statistics': ({'count': len(gate_weights), 'mean': float(np.mean(gate_weights)),
            'minimum': float(np.min(gate_weights)), 'maximum': float(np.max(gate_weights)),
            'zero_fraction': float(np.mean(np.asarray(gate_weights) == 0))} if gate_weights else None)}
    summarized = summarize_job(record, scores)
    save_arrays(array_path, scores=scores)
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


def validation(prepared, *, device='cpu'):
    verify_prepared(prepared)
    if (OUTPUT / 'validation_summary.json').exists():
        return _verify_summary(prepared)
    require(not (OUTPUT / 'selection.json').exists(), 'Validation cannot restart after selection')
    from .research_bplus_v3_data import load_prediction_cache
    jobs, evidence = [], {}
    config = prepared['config']
    bundle = load_prediction_cache(prepared, 'validation')
    positions = _positions(prepared, 'validation', bundle['aligned'])
    features = _open_features(prepared, 'validation', bundle, device)
    variants = expected_methods(prepared)
    total = sum(map(len, variants.values()))
    print(f'VALIDATION: {total} new or resumable K=200 jobs; historical scores are not reused.', flush=True)
    for row in prepared['roster']:
        for method in variants[row['model_id']]:
            print(f'[validation {len(jobs)+1}/{total}] {row["model_id"]}/{method}', flush=True)
            summary, path = _execute_job(prepared, 'validation', row, method,
                config['calibration_budgets'], config['regularization_grid'], bundle, features, positions)
            jobs.append(summary)
            evidence[path.relative_to(OUTPUT).as_posix()] = digest(path)
    # Completeness is checked before publishing a completed validation summary.
    from .research_bplus_v3_results import choose_validation
    choose_validation(jobs, prepared)
    verify_prepared(prepared)
    result = {'schema_version': 3, 'protocol_id': PROTOCOL_ID, 'status': 'completed_validation',
              'prepared_sha256': digest(OUTPUT / 'prepared.json'), 'jobs': jobs,
              'validation_job_sha256': evidence,
              'report_roster': [r['model_id'] for r in prepared['roster']],
              'subject_ids': sorted(positions), 'completed_at_utc': now(),
              'test_used_for_selection': False, 'test_arrays_accessed': False,
              'base_training_performed': False, 'uncalibrated_evaluation_performed': False,
              'disclosure': config['disclosure']}
    freeze_json(OUTPUT / 'validation_summary.json', result)
    state(status='validation_completed', phase='validation')
    return result


def freeze_selection(prepared):
    verify_prepared(prepared)
    summary = _verify_summary(prepared)
    from .research_bplus_v3_results import choose_validation
    selected = choose_validation(summary['jobs'], prepared)
    result = {'schema_version': 3, 'protocol_id': PROTOCOL_ID, 'status': 'frozen_from_validation',
              'prepared_sha256': digest(OUTPUT / 'prepared.json'),
              'validation_summary_sha256': digest(OUTPUT / 'validation_summary.json'),
              'validation_job_sha256': summary['validation_job_sha256'],
              'test_used_for_selection': False, 'all_validation_subjects_used': summary['subject_ids'],
              'disclosure': prepared['config']['disclosure'], **selected}
    # Canonicalize integer-keyed curves before comparing with an existing JSON.
    import json
    result = json.loads(json.dumps(result, allow_nan=False))
    freeze_json(OUTPUT / 'selection.json', result)
    print('FROZEN validation-only calibration settings; prespecified K = 200.', flush=True)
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
                'baseline': None, 'evaluation_coverage': result['evaluation_coverage'],
                'result': _find_selected_cell(result, choice)})
    require(saved['test_job_sha256'] == evidence and saved['tables'] == tables,
            'Test summary does not reproduce its complete selected numerical jobs')
    return saved


def _close_test():
    freeze_json(OUTPUT / 'closure.json', {'status': 'B_plus_v3_completed',
        'prepared_sha256': digest(OUTPUT / 'prepared.json'),
        'selection_sha256': digest(OUTPUT / 'selection.json'),
        'test_summary_sha256': digest(OUTPUT / 'test_summary.json'),
        'base_training_performed': False, 'backbone_updated': False,
        'uncalibrated_evaluation_performed': False,
        'original_A_B_unchanged': True, 'original_B_plus_v1_unchanged': True,
        'original_B_plus_v2_unchanged': True})
    state(status='finished', phase='B_plus_v3_completed')


def evaluate_test(prepared, selection, *, device='cpu', open_test=False):
    require(open_test is True, 'B+ test evaluation requires an explicit --open-test command')
    from .research_bplus_v3_data import guard_test_selection, load_prediction_cache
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
                    [*prepared['config']['output_methods'], 'output_rbf']}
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
                                  'baseline': None, 'evaluation_coverage': result['evaluation_coverage'],
                                  'result': _find_selected_cell(result, choice)})
    guard_test_selection(prepared, selection)
    result = {'schema_version': 3, 'protocol_id': PROTOCOL_ID, 'status': 'completed_test',
              'prepared_sha256': digest(OUTPUT / 'prepared.json'),
              'selection_sha256': digest(OUTPUT / 'selection.json'), 'test_job_sha256': evidence,
              'common_k': selection['common_k'], 'tables': tables,
              'test_used_for_selection': False, 'base_training_performed': False,
              'uncalibrated_evaluation_performed': False,
              'subject_ids': sorted(positions), 'completed_at_utc': now(),
              'disclosure': prepared['config']['disclosure']}
    freeze_json(path, result)
    _verify_test_summary(prepared, selection, result)
    _close_test()
    return result


def _historical_reference(prepared, split):
    """Copy already published K=0 results; never rescore or read prediction arrays."""
    require(split in ('validation', 'test'), 'Unknown historical reference split')
    path = PARENT / (split + '_summary.json')
    relative = path.relative_to(ROOT).as_posix()
    expected = prepared['input_sha256'].get(relative)
    require(expected is not None and digest(path) == expected,
            'Historical uncalibrated summary differs from its frozen binding')
    old = read_json(path)
    entries = ([job for job in old['jobs'] if job['method'] == 'bias']
               if split == 'validation' else old['tables']['baseline_common'])
    by_model = {entry['model_id']: entry['baseline'] for entry in entries}
    require(len(by_model) == len(entries)
            and set(by_model) == {row['model_id'] for row in prepared['roster']},
            'Historical uncalibrated reference does not cover the frozen model roster')
    require(all(value['k'] == 0 for value in by_model.values()),
            'Historical uncalibrated reference must contain only K=0 results')
    return [{'model_id': row['model_id'], 'baseline': by_model[row['model_id']],
             'source_path': relative, 'source_sha256': expected} for row in prepared['roster']]


def export_reports(prepared, selection, test=None):
    """Derived UTF-8 CSVs; no fits and no effect on frozen selection."""
    from .research_bplus_v3_results import export_reports as export
    summary = dict(_verify_summary(prepared))
    summary['historical_uncalibrated_reference'] = {
        'disclosure': ('Previously published v2 K=0 metrics, copied without evaluation. '
                       'They use the old fixed query set, not the new per-draw query sets. '
                       'No paired gain or harm versus K=0 is estimated in v3.'),
        'validation': _historical_reference(prepared, 'validation'),
        'test': _historical_reference(prepared, 'test') if test is not None else [],
    }
    return export(summary, selection, test, OUTPUT / 'reports')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manual-run', action='store_true', help='Explicitly authorize the requested phase')
    parser.add_argument('--phase', choices=('prepare','validation','select','test','all'), required=True)
    parser.add_argument('--open-test', action='store_true', help='Allow only the previously frozen B+ test choices')
    parser.add_argument('--device', choices=('cpu',), default='cpu',
                        help='CPU calibration on verified frozen caches; no network inference')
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
