"""Manual-only, resumable B+ calibration of frozen A/B predictors.

This module defines work; it never starts an experiment on import. All fits are
personal residual/output readouts. No optimizer, base training or backbone
update exists in this workflow. Validation selects K using every held-out
validation identity; the test branch accepts only immutable selected choices.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import time

from .research_bplus_common import (
    ROOT, CONFIG, OUTPUT, PARENT, PROTOCOL_ID, canonical_hash, checked_config,
    digest, exclusive_run, freeze_json, now, project_file, read_json, require,
    safe_stem, save_arrays, snapshot, source_hashes, state, verify_prepared,
    write_json,
)


def build_roster(parent):
    """Preserve 28 report rows; a five-seed family is not a new ensemble."""
    from .research_bplus_features import is_neural_member
    from .research_final_common import report_roster
    members = parent['members']
    lookup = {member['member_id']: member for member in members}
    baseline = parent['mean_baseline']
    require(len(lookup) == len(members) == 105, 'Need all 105 frozen members')
    lookup[baseline['member_id']] = baseline
    candidates = {row['candidate_id']: row for row in parent['candidate_specs']}
    rows = []
    for identity in report_roster(parent):
        if identity == 'naive_guessing':
            selected, mode = [baseline], 'baseline'
        elif identity in candidates:
            spec = candidates[identity]
            selected = []
            for family in spec['families']:
                current = sorted((m for m in members if m.get('family') == family),
                                 key=lambda m: m['seed'])
                require([m['seed'] for m in current] == [11,22,33,44,55],
                        'Ensemble family lacks all trained seeds')
                selected.extend(current)
            require(len(selected) == spec['member_count'], 'Ensemble member count differs')
            require(all(abs(w - 1.0 / len(selected)) < 1e-12
                        for w in spec['member_weights'].values()), 'Need original equal weights')
            mode = 'ensemble'
        else:
            selected = sorted((m for m in members if m['experiment'] == identity),
                              key=lambda m: m['seed'])
            require([m['seed'] for m in selected] == [11,22,33,44,55],
                    'Family lacks all five trained seeds')
            mode = 'family'
        rows.append({'model_id': identity, 'mode': mode,
                     'member_ids': [m['member_id'] for m in selected],
                     'seeds': [m['seed'] for m in selected] if mode == 'family' else [mode],
                     'feature_eligible': all(is_neural_member(m) for m in selected)})
    require(len(rows) == 28 and sum(is_neural_member(m) for m in members) == 55,
            'B+ roster must retain 28 rows and 55 neural checkpoints')
    return rows, lookup


def prepare():
    """Freeze metadata-only partitions/orders; explicit CLI execution required."""
    from .research_bplus_sampling import build_partitions, diverse_order, sampling_policy
    path = OUTPUT / 'prepared.json'
    if path.exists():
        prepared = read_json(path)
        verify_prepared(prepared)
        return prepared
    config = checked_config(read_json(CONFIG))
    parent = read_json(PARENT / 'prepared.json')
    from .research_final_common import verify_sources
    verify_sources(parent)
    closure = read_json(PARENT / 'closure.json')
    require(closure['status'] == 'A_and_B_closed'
            and closure['prepared_sha256'] == digest(PARENT / 'prepared.json')
            and closure['test_summary_sha256'] == digest(PARENT / 'test_summary.json'),
            'B+ needs the completed, unchanged A/B evaluation')
    directory = project_file(parent['data']['split_dir'])
    certificate = read_json(directory / 'validation.json')
    manifest_path, records_path = directory / 'split_manifest.json', directory / 'source_records.json'
    require(digest(directory / 'validation.json') == parent['data']['validation_sha256']
            and digest(manifest_path) == certificate['input_artifact_sha256']['split_manifest.json'],
            'Original split metadata changed')
    manifest, records = read_json(manifest_path), read_json(records_path)
    partitions = build_partitions(manifest, records, config['chronology_override'])
    for split, subjects in partitions.items():
        require(sorted(subjects) == config['expected_subjects'][split], 'Unexpected B+ subject roster')
        require(sum(p['support_count'] + p['query_count'] for p in subjects.values())
                == config['expected_counts'][split], 'Original split row count differs')
        for subject, partition in subjects.items():
            partition['support_orders'] = [
                diverse_order(manifest['samples'], partition['support_indices'], repeat,
                              seed=config['sampling_seed'])[:max(config['calibration_budgets'])]
                for repeat in range(config['support_repeats'])]
    roster, _ = build_roster(parent)
    inputs = [PARENT / name for name in ('prepared.json', 'closure.json', 'validation_summary.json',
                                       'test_summary.json', 'selection.json', 'test_release.json')]
    inputs += [manifest_path, records_path, directory / 'validation.json']
    prepared = {
        'schema_version': 1, 'protocol_id': PROTOCOL_ID, 'status': 'prepared_not_fitted',
        'created_at_utc': now(), 'config': config, 'source_sha256': source_hashes(),
        'input_sha256': {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
        'parent_prepared_sha256': digest(PARENT / 'prepared.json'),
        'partitions': partitions, 'sampling_policy': sampling_policy(), 'roster': roster,
        'geometry': parent['config']['geometry'], 'calibration_started': False,
        'base_training_performed': False, 'test_arrays_accessed': False,
        'disclosure': config['disclosure'],
    }
    snapshot(prepared)
    freeze_json(path, prepared)
    print('PREPARED: 28 rows; 20 positive K budgets; 10 shared nested support orders; no fits.', flush=True)
    return prepared


def expected_methods(prepared):
    config = prepared['config']
    return {row['model_id']: [*config['output_methods'],
                             *([config['feature_method']] if row['feature_eligible'] else [])]
            for row in prepared['roster']}


def _positions(prepared, split, aligned):
    import numpy as np
    position = {int(index): i for i, index in enumerate(aligned['source_indices'])}
    require(len(position) == len(aligned['source_indices']), 'Duplicate cached source indices')
    result = {}
    for subject, part in prepared['partitions'][split].items():
        query = np.asarray([position[i] for i in part['query_indices']], dtype=np.int64)
        orders = np.asarray([[position[i] for i in order] for order in part['support_orders']], dtype=np.int64)
        require(all(aligned['subject_ids'][query] == subject)
                and all(aligned['subject_ids'][orders.reshape(-1)] == subject),
                'B+ subject/source alignment differs')
        require(not set(query) & set(orders.reshape(-1)), 'Support/query leakage')
        result[subject] = {'query': query, 'orders': orders}
    return result


def _open_features(prepared, parent, split, bundle, device, *, selection=None, member_ids=None):
    """One extraction pass per existing neural checkpoint, resumable by member."""
    import numpy as np
    from .research_bplus_data import cached_features, guard_test_selection
    from .research_bplus_features import is_neural_member
    from .research_final_data import open_final_split
    if split == 'test':
        guard_test_selection(prepared, selection)
    release = read_json(PARENT / 'test_release.json') if split == 'test' else None
    dataset = open_final_split(parent, split, release=release)
    features = {}
    try:
        require(np.array_equal(dataset.indices, bundle['aligned']['source_indices']),
                'Neural feature view differs from cached source indices')
        members = [m for m in parent['members'] if is_neural_member(m)
                   and (member_ids is None or m['member_id'] in member_ids)]
        for number, member in enumerate(members, 1):
            identity = member['member_id']
            state(status='running', phase=split + '_features', active_member=identity,
                  active_number=number, total_members=len(members))
            print(f'[{split} feature {number}/{len(members)}] {identity}', flush=True)
            features[identity] = cached_features(
                member, dataset, parent, prepared, bundle['aligned'], bundle['predictions'][identity],
                device=device, test_selection=selection)
    finally:
        dataset.close()
    return features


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
    from .research_bplus_results import METRICS, summarize_job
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


def _execute_job(prepared, split, row, method, ks, alphas, bundle, features, positions):
    """Personal fits receive support labels only; query labels reach scoring only."""
    import numpy as np
    from .research_bplus_math import calibrate_features_path, calibrate_output
    from .research_bplus_results import METRICS, summarize_job
    path, array_path = _job_paths(split, row['model_id'], method, ks, alphas)
    if path.exists():
        summary, record = _read_job(path, prepared)
        require(record['model_id'] == row['model_id'] and record['method'] == method
                and record['split'] == split and record['ks'] == ks and record['alphas'] == alphas,
                'Existing B+ job specification changed')
        print(f'  SKIP verified {row["model_id"]}/{method}', flush=True)
        return summary, path
    require(not (split == 'validation' and (OUTPUT / 'selection.json').exists()),
            'Cannot add validation fits after B+ selection was frozen')
    config = prepared['config']
    subjects = sorted(positions)
    repeated = config['support_repeats']
    base_predictions = _row_predictions(row, bundle)
    targets = bundle['aligned']['targets_xy_float64']
    query_all = np.concatenate([positions[s]['query'] for s in subjects])
    query_targets_mm = targets[query_all] / config['pixels_per_mm']
    target_sst = float(np.sum((query_targets_mm - query_targets_mm.mean(axis=0)) ** 2))
    scores = np.full((len(ks), len(alphas), len(subjects), repeated,
                      len(base_predictions), len(METRICS)), np.nan, dtype=np.float64)
    baseline = np.empty((len(subjects), len(base_predictions), len(METRICS)), dtype=np.float64)
    started = time.perf_counter()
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
                require(len(support) == k, 'Insufficient personal support budget')
                if method == 'feature_ridge':
                    if row['mode'] == 'ensemble':
                        corrected = {float(a): np.zeros((len(query), 2)) for a in alphas}
                        for identity in row['member_ids']:
                            base, z = bundle['predictions'][identity], features[identity]
                            path_result = calibrate_features_path(
                                z[support], base[support], targets[support], z[query], base[query], alphas)
                            for a in alphas:
                                corrected[float(a)] += path_result['predictions'][float(a)] / len(row['member_ids'])
                        for ai, a in enumerate(alphas):
                            scores[ki, ai, si, repeat, 0] = _metric_vector(
                                corrected[float(a)], targets[query], subject, prepared)
                    else:
                        for di, identity in enumerate(row['member_ids']):
                            base, z = bundle['predictions'][identity], features[identity]
                            path_result = calibrate_features_path(
                                z[support], base[support], targets[support], z[query], base[query], alphas)
                            for ai, a in enumerate(alphas):
                                scores[ki, ai, si, repeat, di] = _metric_vector(
                                    path_result['predictions'][float(a)], targets[query], subject, prepared)
                else:
                    for di, base in enumerate(base_predictions):
                        for ai, a in enumerate(alphas):
                            predicted = calibrate_output(
                                base[support], targets[support], base[query], method, a,
                                screen_center=config['screen_center_px'], screen_scale=config['screen_scale_px'])
                            scores[ki, ai, si, repeat, di] = _metric_vector(
                                predicted, targets[query], subject, prepared)
    record = {
        'schema_version': 1, 'protocol_id': PROTOCOL_ID, 'status': 'completed',
        'prepared_sha256': digest(OUTPUT / 'prepared.json'), 'split': split,
        'partition_sha256': canonical_hash(prepared['partitions'][split]),
        'model_id': row['model_id'], 'mode': row['mode'], 'member_ids': row['member_ids'],
        'method': method, 'ks': ks, 'alphas': alphas, 'subjects': subjects, 'seeds': row['seeds'],
        'support_draw_count': repeated, 'query_counts': [len(positions[s]['query']) for s in subjects],
        'pooled_target_sst_mm2': target_sst, 'metric_names': list(METRICS),
        'elapsed_seconds': time.perf_counter() - started, 'completed_at_utc': now(),
        'arrays_path': array_path.relative_to(OUTPUT).as_posix(),
        'base_training_performed': False, 'backbone_updated': False,
        'test_used_for_selection': False,
    }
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
    parent = verify_prepared(prepared)
    if (OUTPUT / 'validation_summary.json').exists():
        return _verify_summary(prepared)
    require(not (OUTPUT / 'selection.json').exists(), 'Validation cannot restart after selection')
    from .research_bplus_data import load_prediction_cache
    bundle = load_prediction_cache(parent, 'validation', bplus_prepared=prepared)
    positions = _positions(prepared, 'validation', bundle['aligned'])
    jobs, evidence = [], {}
    config = prepared['config']
    # Cheap all-model output corrections precede optional raw EEG access.
    for row in prepared['roster']:
        for method in config['output_methods']:
            summary, path = _execute_job(prepared, 'validation', row, method,
                config['calibration_budgets'], config['regularization_grid'], bundle, {}, positions)
            jobs.append(summary)
            evidence[path.relative_to(OUTPUT).as_posix()] = digest(path)
    features = _open_features(prepared, parent, 'validation', bundle, device)
    for row in prepared['roster']:
        if row['feature_eligible']:
            summary, path = _execute_job(prepared, 'validation', row, config['feature_method'],
                config['calibration_budgets'], config['regularization_grid'], bundle, features, positions)
            jobs.append(summary)
            evidence[path.relative_to(OUTPUT).as_posix()] = digest(path)
    # Completeness is checked before publishing a completed validation summary.
    from .research_bplus_results import select_validation
    select_validation(jobs, [r['model_id'] for r in prepared['roster']],
                      config['calibration_budgets'], expected_methods=expected_methods(prepared))
    verify_prepared(prepared)
    result = {'schema_version': 1, 'protocol_id': PROTOCOL_ID, 'status': 'completed_validation',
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
    from .research_bplus_results import select_validation
    selected = select_validation(summary['jobs'], summary['report_roster'],
        prepared['config']['calibration_budgets'], expected_methods=expected_methods(prepared))
    result = {'schema_version': 1, 'protocol_id': PROTOCOL_ID, 'status': 'frozen_from_validation',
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
    tables, evidence, jobs = {'common': [], 'individual': []}, {}, {}
    for row in prepared['roster']:
        for label, choice_name in (('common', 'common_choices'), ('individual', 'individual_choices')):
            choice = selection[choice_name][row['model_id']]
            require(choice['k'] == (selection['common_k'] if label == 'common'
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
    freeze_json(OUTPUT / 'closure.json', {'status': 'B_plus_completed',
        'prepared_sha256': digest(OUTPUT / 'prepared.json'),
        'selection_sha256': digest(OUTPUT / 'selection.json'),
        'test_summary_sha256': digest(OUTPUT / 'test_summary.json'),
        'base_training_performed': False, 'original_A_B_unchanged': True})
    state(status='finished', phase='B_plus_completed')


def evaluate_test(prepared, selection, *, device='cuda', open_test=False):
    require(open_test is True, 'B+ test evaluation requires an explicit --open-test command')
    from .research_bplus_data import guard_test_selection, load_prediction_cache
    parent = verify_prepared(prepared)
    guard_test_selection(prepared, selection)
    path = OUTPUT / 'test_summary.json'
    if path.exists():
        saved = _verify_test_summary(prepared, selection, read_json(path))
        _close_test()
        return saved
    bundle = load_prediction_cache(parent, 'test', test_selection=selection, bplus_prepared=prepared)
    positions = _positions(prepared, 'test', bundle['aligned'])
    choices = [selection[name][row['model_id']] for row in prepared['roster']
               for name in ('common_choices', 'individual_choices')]
    feature_rows = {c['model_id'] for c in choices if c['method'] == 'feature_ridge'}
    feature_ids = {m for row in prepared['roster'] if row['model_id'] in feature_rows for m in row['member_ids']}
    features = (_open_features(prepared, parent, 'test', bundle, device, selection=selection,
                               member_ids=feature_ids)
                if any(c['method'] == 'feature_ridge' for c in choices) else {})
    tables, evidence = {'common': [], 'individual': []}, {}
    for row in prepared['roster']:
        for label, choice_name in (('common', 'common_choices'), ('individual', 'individual_choices')):
            choice = selection[choice_name][row['model_id']]
            require(choice['k'] == (selection['common_k'] if label == 'common'
                                   else selection['model_k'][row['model_id']]), 'Frozen budget mismatch')
            result, job_path = _execute_job(prepared, 'test', row, choice['method'],
                [choice['k']], [choice['alpha']], bundle, features, positions)
            evidence[job_path.relative_to(OUTPUT).as_posix()] = digest(job_path)
            tables[label].append({'model_id': row['model_id'], 'selected_on': 'validation',
                                  'k': choice['k'], 'method': choice['method'], 'alpha': choice['alpha'],
                                  'baseline': result['baseline'], 'result': _find_selected_cell(result, choice)})
    guard_test_selection(prepared, selection)
    result = {'schema_version': 1, 'protocol_id': PROTOCOL_ID, 'status': 'completed_test',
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
    """Derived UTF-8 CSVs/figures; no fits and no effect on frozen selection."""
    from .research_bplus_results import METRICS
    summary = _verify_summary(prepared)
    directory = OUTPUT / 'reports'
    directory.mkdir(parents=True, exist_ok=True)
    def write_csv(name, rows, fields):
        target = directory / name
        tmp = target.with_suffix('.csv.tmp')
        with tmp.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, target)
    curve_rows = []
    for job in summary['jobs']:
        for cell in job['cells']:
            curve_rows.append({'model': job['model_id'], 'method': job['method'],
                               'k': cell['k'], 'alpha': cell['alpha'], **cell['macro']})
    write_csv('validation_curves.csv', curve_rows, ['model','method','k','alpha', *METRICS])
    chosen_rows = []
    by_job = {(j['model_id'],j['method']):j for j in summary['jobs']}
    for label, choice_name in (('common','common_choices'),('individual','individual_choices')):
        for model, choice in selection[choice_name].items():
            cell = _find_selected_cell(by_job[(model,choice['method'])], choice)
            chosen_rows.append({'budget_policy': label, 'model': model, 'k': choice['k'],
                'method': choice['method'], 'alpha': choice['alpha'], **cell['macro']})
    write_csv('validation_selected.csv', chosen_rows,
              ['budget_policy','model','k','method','alpha', *METRICS])
    if test is not None:
        rows = [{'budget_policy': label, 'model': r['model_id'], 'k':r['k'],
                 'method':r['method'], 'alpha':r['alpha'], **r['result']['macro']}
                for label, table in test['tables'].items() for r in table]
        write_csv('test_selected.csv', rows, ['budget_policy','model','k','method','alpha', *METRICS])
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Plotting unavailable; complete machine-readable JSON and CSV reports were saved.', flush=True)
        return
    fig, axes = plt.subplots(7, 4, figsize=(17, 23), constrained_layout=True)
    for axis, row in zip(axes.flat, prepared['roster']):
        model = row['model_id']
        values = selection['chosen_by_k'][model]
        ks = sorted(map(int, values))
        errors = [values[str(k)]['macro_rmse_mm'] if str(k) in values
                  else values[k]['macro_rmse_mm'] for k in ks]
        axis.plot(ks, errors, marker='.', linewidth=1)
        axis.axvline(selection['common_k'], color='orange', linestyle='--', label='Common K')
        axis.axvline(selection['model_k'][model], color='green', linestyle=':', label='Individual K')
        axis.set(title=model, xlabel='Calibration windows K', ylabel='Validation macro RMSE (mm)')
        axis.grid(alpha=0.2)
    axes.flat[0].legend(fontsize=7)
    fig.savefig(directory / 'validation_budget_curves.png', dpi=130)
    plt.close(fig)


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
            return 0
        except KeyboardInterrupt:
            state(status='interrupted', resume='Repeat the same command; completed hash-verified jobs are reused.')
            print('STOPPED. Completed jobs are preserved. Repeat the same manual command to resume.', flush=True)
            return 130
        except Exception as error:
            state(status='failed', error_type=type(error).__name__, error=str(error))
            raise
