"""Pure v3 aggregation for draw-specific, purged within-recording queries.

K is fixed at 200. Each draw has its own query set. This run evaluates only
calibrated predictions; historical uncalibrated results are never recomputed.
Importing this module performs no IO, model inference, or fitting.
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from pathlib import Path

import numpy as np

from .research_bplus_results import (
    METRICS, _metric_array, _metric_dict, _number, _seed_list, _unique,
)
from .research_bplus_math import select_from_scores
from .research_bplus_v2_results import _differences, _finite, _flatten, _write_csv

__all__ = ['METRICS', 'summarize_job', 'choose_validation', 'export_reports']
_RMSE = METRICS.index('coordinate_rmse_mm')
_MSE = METRICS.index('mse_mm2')
_R2 = METRICS.index('r2_percent')


def _counts(values, shape, label, minimum=1):
    raw = np.asarray(values)
    if (raw.shape != shape or raw.dtype.kind not in 'iu'
            or np.any(raw < minimum)):
        raise ValueError(f'{label} must have shape {shape} with integers >= {minimum}')
    return raw.astype(np.int64)


def _aggregate(values, subjects, counts, pooled_sst):
    """Pool each draw/seed separately, using its actual query population."""
    totals = counts.sum(axis=0)
    weights = counts / totals[None, :]
    pooled = np.sum(values * weights[:, :, None, None], axis=0)
    pooled[..., _RMSE] = np.sqrt(pooled[..., _MSE])
    pooled[..., _R2] = np.nan
    positive = pooled_sst > 0
    pooled[positive, :, _R2] = 100.0 * (
        1.0 - 2.0 * totals[positive, None] * pooled[positive, :, _MSE]
        / pooled_sst[positive, None])
    per_subject = values.mean(axis=(1, 2))
    by_seed = values.mean(axis=(0, 1))
    by_draw = values.mean(axis=(0, 2))
    return {
        'macro': _metric_dict(per_subject.mean(axis=0)),
        'pooled': _metric_dict(pooled.mean(axis=(0, 1))),
        'per_subject': {subject: _metric_dict(row)
                        for subject, row in zip(subjects, per_subject, strict=True)},
        'seed_sd': _metric_dict(np.std(by_seed, axis=0, ddof=0)),
        'support_draw_sd': _metric_dict(np.std(by_draw, axis=0, ddof=0)),
        'standard_deviation_ddof': 0,
        'per_draw': [
            {'draw_index': draw, 'query_counts': counts[:, draw].tolist(),
             'query_count_total': int(totals[draw]),
             'macro': _metric_dict(by_draw[draw]),
             'pooled': _metric_dict(pooled[draw].mean(axis=0))}
            for draw in range(values.shape[1])],
    }


def summarize_job(meta, scores):
    """Summarize calibrated K/alpha/subject/draw/seed/metric scores only.

    No uncalibrated score array is accepted. Required counts have axes subject/draw;
    target SST is one total per draw, centered over all that draw's query rows.
    Legacy scalar totals are emitted for selection compatibility only.
    """
    if not isinstance(meta, Mapping):
        raise ValueError('meta must be a mapping')
    for field in ('model_id', 'method', 'split'):
        if not isinstance(meta.get(field), str) or not meta[field].strip():
            raise ValueError(f'meta.{field} must be a nonempty string')
    if meta['split'] not in ('validation', 'test'):
        raise ValueError('split must be validation or test')
    ks = _unique(meta['ks'], 'ks', integer=True)
    if ks != [200]:
        raise ValueError('v3 uses only the fixed K=200 budget')
    subjects = _unique(meta['subjects'], 'subjects')
    seeds = _seed_list(meta['seeds'])
    alphas = [_number(alpha, 'alpha') for alpha in meta['alphas']]
    if not alphas or len(set(alphas)) != len(alphas):
        raise ValueError('alphas must be nonempty and unique')
    raw = np.asarray(scores)
    if raw.ndim != 6 or raw.shape[3] < 1:
        raise ValueError('scores must have axes K, alpha, subject, draw, seed, metric')
    draws = raw.shape[3]
    if 'support_draw_count' in meta and meta['support_draw_count'] != draws:
        raise ValueError('score support-draw dimension does not match metadata')
    shape = (len(subjects), draws)
    counts = _counts(meta['query_counts_per_draw'], shape, 'query_counts_per_draw')
    sst = np.asarray(meta['pooled_target_sst_mm2_per_draw'])
    if sst.shape != (draws,) or sst.dtype.kind not in 'iuf':
        raise ValueError('pooled_target_sst_mm2_per_draw must contain one numeric SST per draw')
    sst = np.asarray([_number(item, 'pooled_target_sst_mm2_per_draw') for item in sst])
    values = _metric_array(
        scores, 'scores', (1, len(alphas), len(subjects), draws, len(seeds), len(METRICS)))
    coverage = {'subjects': subjects, 'query_counts_per_draw': counts.tolist(),
                'support_counts_per_draw': np.full(shape, 200, dtype=int).tolist()}
    for field in ('support_counts_per_draw', 'excluded_counts_per_draw'):
        if field in meta:
            array = _counts(meta[field], shape, field, minimum=0)
            if field == 'support_counts_per_draw' and np.any(array != 200):
                raise ValueError('every calibration support draw must contain exactly 200 samples')
            coverage[field] = array.tolist()
    cells = []
    for index, alpha in enumerate(alphas):
        cell = _aggregate(values[0, index], subjects, counts, sst)
        cell.update(k=200, alpha=alpha)
        cells.append(cell)
    return {
        'model_id': meta['model_id'], 'method': meta['method'], 'split': meta['split'],
        'ks': ks, 'alphas': alphas, 'subjects': subjects, 'seeds': seeds,
        'query_counts_per_draw': counts.tolist(),
        'pooled_target_sst_mm2_per_draw': sst.tolist(),
        'query_counts': counts.sum(axis=1).tolist(),
        'pooled_target_sst_mm2': float(sst.sum()),
        'legacy_total_policy': 'query_counts_and_scalar_SST_sum_repeated_draw_populations_not_unique_samples',
        'support_draw_count': draws, 'metrics': list(METRICS),
        'cells': cells, 'baseline': None, 'evaluation_coverage': coverage,
        'macro_policy': 'equal_subject_weight_after_equal_draw_and_seed_average',
        'pooled_policy': 'pool_with_actual_query_counts_and_target_SST_for_each_draw_seed_then_average',
        'baseline_policy': 'not_recomputed_previous_results_are_historical_reference_only',
        'undefined_policy': 'undefined_R2_propagates_to_null_without_dropping_cells',
        'uncertainty_policy': 'population_SD_describes_seed_or_draw_variation_not_independent_subject_CI',
    }


def choose_validation(jobs, prepared):
    """Choose method/alpha from every validation subject at fixed K=200."""
    config = prepared['config']
    if config['calibration_budgets'] != [200]:
        raise ValueError('v3 selection permits only K=200')
    partition = prepared.get('partitions', {}).get('validation')
    if not isinstance(partition, Mapping) or not partition:
        raise ValueError('v3 selection requires prepared validation draw partitions')
    declared = config.get('expected_subjects', {}).get('validation')
    if declared is not None and set(partition) != set(declared):
        raise ValueError('prepared partition must contain all declared validation subjects')
    repeats = config['support_repeats']
    for subject, item in partition.items():
        draws = item['draws']
        if len(draws) != repeats:
            raise ValueError('prepared partition must contain all declared support repeats')
        for draw in draws:
            count = draw['query_count']
            if (isinstance(count, bool) or not isinstance(count, Integral) or count < 1
                    or len(draw['query_indices']) != count):
                raise ValueError('prepared draw query count must match its nonempty query indices')
            if draw['support_count'] != 200 or len(draw['support_indices']) != 200:
                raise ValueError('prepared draw must contain exactly 200 support samples')
    rows = list(jobs)
    signature = None
    for job in rows:
        if job.get('split') != 'validation':
            raise ValueError('selection accepts validation jobs only')
        if set(job['subjects']) != set(partition):
            raise ValueError('all declared validation subjects must be present in every job')
        wanted = [[draw['query_count'] for draw in partition[subject]['draws']]
                  for subject in job['subjects']]
        counts = _counts(job['query_counts_per_draw'],
                         (len(job['subjects']), repeats), 'query_counts_per_draw')
        if counts.tolist() != wanted:
            raise ValueError('query counts per draw differ from the prepared partition')
        if job['query_counts'] != counts.sum(axis=1).tolist():
            raise ValueError('legacy query counts must equal the repeated-draw totals')
        sst = [_number(value, 'pooled_target_sst_mm2_per_draw')
               for value in job['pooled_target_sst_mm2_per_draw']]
        if len(sst) != repeats or job['pooled_target_sst_mm2'] != float(np.sum(sst)):
            raise ValueError('target SST totals do not match all draw-specific populations')
        current = (tuple(job['subjects']), tuple(map(tuple, wanted)), tuple(sst))
        if signature is None:
            signature = current
        elif signature != current:
            raise ValueError('validation jobs must use identical draw-specific populations and SST')
        if job['support_draw_count'] != repeats:
            raise ValueError('every validation job must contain all declared support draws')
        if sorted(job['alphas']) != sorted(config['regularization_grid']):
            raise ValueError('every validation job must contain the complete regularization grid')
        if job.get('baseline') is not None:
            raise ValueError('new v3 jobs must not include recomputed uncalibrated results')
    roster = _unique([row['model_id'] if isinstance(row, Mapping) else row
                      for row in prepared['roster']], 'roster')
    count = config.get('expected_counts', {}).get('report_rows')
    if count is not None and len(roster) != count:
        raise ValueError('prepared roster must contain all declared report models')
    expected = prepared.get('expected_methods')
    if not isinstance(expected, Mapping) or set(expected) != set(roster):
        raise ValueError('expected_methods must explicitly declare every and only the report models')
    order = _unique(config['method_order'], 'method_order')
    baseline_order = _unique(config['baseline_method_order'], 'baseline_method_order')
    if not set(baseline_order) <= set(order):
        raise ValueError('baseline methods must be contained in the declared method order')
    baseline_methods = {model: [method for method in baseline_order if method in expected[model]]
                        for model in roster}
    if any(not methods for methods in baseline_methods.values()):
        raise ValueError('every report model requires a calibrated baseline method')
    selected = _select_calibrated(rows, roster, expected, order)
    baseline = _select_calibrated(
        [job for job in rows if job['method'] in baseline_methods[job['model_id']]],
        roster, baseline_methods, baseline_order)
    selected.update({
        'baseline_choices_common': baseline['common_choices'],
        'baseline_choices_individual': baseline['individual_choices'],
        'baseline_selection': baseline,
    })
    selected['comparison_policy'] = {
        'k_selection': 'K_is_prespecified_as_200_not_optimized',
        'policy_aliases': 'common_and_individual_are_identical_fixed_K200_views_not_independent_experiments',
        'query_partition': 'per_draw_complement_after_support_and_overlap_purge',
        'query_pairing': 'all_calibrated_methods_use_exact_same_queries_within_each_draw',
        'baseline_methods': baseline_methods,
        'baseline_meaning': 'selected_corrected_calibrated_method_not_uncalibrated_K0',
        'uncalibrated_policy': 'not_recomputed_previous_results_are_historical_reference_only',
        'historical_comparison': 'different_query_populations_no_paired_K0_deltas_or_improvement_claims',
        'baseline_selection_split': 'validation',
        'test_selection': 'never_select_methods_or_regularization_from_test_scores',
        'weights': 'equal_validation_subjects_then_equal_report_models',
    }
    selected['selection_disclosure'] = (
        'K=200 is prespecified. Method and alpha are selected using validation only. '
        'Common and individual policy tables are identical aliases. Queries change '
        'with the shared support draw; this within-recording experiment differs from v2.')
    return selected


def _select_calibrated(jobs, roster, expected, method_order):
    """Complete-grid selection without an uncalibrated baseline dependency."""
    ranks = {method: index for index, method in enumerate(method_order)}
    by_model = {model: {} for model in roster}
    for job in jobs:
        model, method = job.get('model_id'), job.get('method')
        if model not in by_model or method not in ranks:
            raise ValueError('unexpected model or calibration method')
        if method in by_model[model]:
            raise ValueError('duplicate model/method job')
        if _unique(job['ks'], 'job.ks', integer=True) != [200]:
            raise ValueError('every validation job must cover exactly the fixed K=200 budget')
        alphas = [_number(value, 'job.alpha') for value in job['alphas']]
        if not alphas or len(alphas) != len(set(alphas)):
            raise ValueError('job alphas must be unique and nonempty')
        candidates = {}
        for cell in job['cells']:
            k, alpha = cell['k'], _number(cell['alpha'], 'cell.alpha')
            if (isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral)
                    or k != 200 or alpha not in alphas or alpha in candidates):
                raise ValueError('duplicate or unexpected score cell')
            candidates[alpha] = {'model_id': model, 'k': 200, 'method': method,
                                  'alpha': alpha, 'macro_rmse_mm': _number(
                                      cell['macro']['coordinate_rmse_mm'], 'cell macro RMSE')}
        if set(candidates) != set(alphas):
            raise ValueError('selection job has missing K/alpha score cells')
        by_model[model][method] = {'job': job, 'candidates': candidates}
    choices, scores = {}, {}
    for model in roster:
        methods = set(_unique(expected[model], f'expected_methods[{model}]'))
        if not methods <= set(ranks) or set(by_model[model]) != methods:
            raise ValueError(f'incomplete method roster for {model}')
        seeds = None
        coverage = None
        candidates = []
        for item in by_model[model].values():
            job = item['job']
            signature = tuple(_seed_list(job['seeds']))
            if seeds is None:
                seeds, coverage = signature, job['evaluation_coverage']
            elif seeds != signature or coverage != job['evaluation_coverage']:
                raise ValueError('methods for a model must have identical seeds and query coverage')
            candidates.extend(item['candidates'].values())
        choice = min(candidates,
                     key=lambda value: (value['macro_rmse_mm'], ranks[value['method']], value['alpha']))
        choices[model] = {200: choice}
        scores[model] = {200: choice['macro_rmse_mm']}
    result = select_from_scores(scores)
    result.update({
        'split_used_for_selection': 'validation', 'expected_roster': roster,
        'candidate_ks': [200], 'method_order': list(method_order), 'chosen_by_k': choices,
        'common_choices': {model: choices[model][200] for model in roster},
        'individual_choices': {model: choices[model][200] for model in roster},
        'method_alpha_tie_break': 'declared_method_order_then_smaller_alpha_for_exact_ties',
        'selection_disclosure': 'Method and alpha selected on validation only; K=200 prespecified.',
        'test_policy': 'Evaluate frozen calibrated choices only; do not recompute uncalibrated predictions.',
    })
    return result


def _coverage_rows(coverage, split):
    subjects = _unique(coverage['subjects'], 'coverage.subjects')
    values = np.asarray(coverage['query_counts_per_draw'])
    if values.ndim != 2 or values.shape[0] != len(subjects) or values.shape[1] < 1:
        raise ValueError('report coverage must contain each subject and draw')
    counts = _counts(values, values.shape, 'coverage.query_counts_per_draw')
    supports = _counts(coverage['support_counts_per_draw'], values.shape,
                       'coverage.support_counts_per_draw')
    excluded = (None if 'excluded_counts_per_draw' not in coverage else
                _counts(coverage['excluded_counts_per_draw'], values.shape,
                        'coverage.excluded_counts_per_draw', minimum=0))
    return [
        {'split': split, 'subject_id': subject, 'draw_index': draw,
         'support_count': int(supports[index, draw]),
         'query_count': int(counts[index, draw]),
         'excluded_count': None if excluded is None else int(excluded[index, draw]),
         'query_policy': 'support_complement_with_overlap_and_same_presentation_purge'}
        for index, subject in enumerate(subjects) for draw in range(values.shape[1])]


def export_reports(summary, selection, test, output_dir):
    """Export calibrated results, plus separately labeled historical K=0 data.

    Historical values, if supplied, must already exist in a frozen parent
    summary. They are copied into a separate CSV with no gains or deltas against
    new results: old and new query populations are different.
    """
    if (selection.get('candidate_ks') != [200] or selection.get('common_k') != 200
            or selection['common_choices'] != selection['individual_choices']
            or selection['baseline_choices_common'] != selection['baseline_choices_individual']):
        raise ValueError('v3 reports require identical fixed-K200 policy aliases')
    jobs = list(summary['jobs'])
    if not jobs or any(job.get('split') != 'validation' for job in jobs):
        raise ValueError('reports require validation jobs only')
    if selection.get('split_used_for_selection') != 'validation':
        raise ValueError('reports require frozen validation choices')
    roster = list(selection['expected_roster'])
    if set(job['model_id'] for job in jobs) != set(roster):
        raise ValueError('validation summary and selection rosters differ')
    if any(job.get('baseline') is not None for job in jobs):
        raise ValueError('new result summaries must not contain recomputed uncalibrated metrics')
    coverage = jobs[0]['evaluation_coverage']
    if any(job['evaluation_coverage'] != coverage for job in jobs):
        raise ValueError('validation report jobs must use identical evaluation coverage')
    coverage_rows = _coverage_rows(coverage, 'validation')
    curves, subjects, paired = [], [], []
    for job in jobs:
        for cell in job['cells']:
            info = {'split': 'validation', 'model_id': job['model_id'], 'method': job['method'],
                    'k': cell['k'], 'alpha': cell['alpha']}
            curves.append({**info, **_flatten(cell)})
            subjects.extend(_subject_rows(cell, info))
    for scope in ('common', 'individual'):
        for model in roster:
            choice = _choices(selection, 'proposed_' + scope)[model]
            reference = _choices(selection, 'baseline_' + scope)[model]
            if choice['k'] != reference['k'] or choice['k'] != 200:
                raise ValueError('calibrated baseline comparison must use K=200')
            cell, corrected = _find_cell(jobs, choice), _find_cell(jobs, reference)
            paired.append({
                'policy': scope, 'model_id': model, 'k': 200,
                'proposed_method': choice['method'], 'proposed_alpha': choice['alpha'],
                'corrected_baseline_method': reference['method'],
                'corrected_baseline_alpha': reference['alpha'],
                **_flatten(cell, 'proposed_'), **_flatten(corrected, 'corrected_baseline_'),
                **_differences(cell, corrected, 'corrected_baseline'),
                'baseline_meaning': 'calibrated_corrected_baseline_at_K200',
            })
    tables = {
        'validation_curves': curves, 'validation_per_subject': subjects,
        'validation_selected_comparison': paired,
        'validation_common_curve': [{
            'k': 200, 'proposed_mean_model_macro_rmse_mm': _at_k(selection['common_curve'], 200),
            'corrected_baseline_mean_model_macro_rmse_mm':
                _at_k(selection['baseline_selection']['common_curve'], 200),
            'budget_policy': 'K200_prespecified_not_selected',
        }],
    }
    if test is not None:
        policies = ('baseline_common', 'proposed_common', 'baseline_individual', 'proposed_individual')
        if set(test['tables']) != set(policies):
            raise ValueError('test summary must contain all four frozen comparison policies')
        indexed = {}
        for policy in policies:
            entries = list(test['tables'][policy])
            if len(entries) != len(roster) or {entry['model_id'] for entry in entries} != set(roster):
                raise ValueError('every test policy must contain each report model exactly once')
            indexed[policy] = {entry['model_id']: entry for entry in entries}
            for entry in entries:
                choice = _choices(selection, policy)[entry['model_id']]
                if (any(entry[field] != choice[field] for field in ('model_id', 'k', 'method', 'alpha'))
                        or any(entry['result'][field] != choice[field] for field in ('k', 'alpha'))):
                    raise ValueError('test result does not match the frozen validation choice')
                if entry.get('baseline') is not None:
                    raise ValueError('new test results must not contain uncalibrated metrics')
        entries = [entry for table in indexed.values() for entry in table.values()]
        if not entries:
            raise ValueError('test reports require selected results')
        test_coverage = entries[0]['evaluation_coverage']
        if any(entry['evaluation_coverage'] != test_coverage for entry in entries):
            raise ValueError('test report policies must use identical evaluation coverage')
        coverage_rows.extend(_coverage_rows(test_coverage, 'test'))
        test_rows, test_subjects = [], []
        for policy in policies:
            scope = policy.rsplit('_', 1)[1]
            for model in roster:
                entry = indexed[policy][model]
                reference = indexed['baseline_' + scope][model]
                info = {field: entry[field] for field in ('model_id', 'k', 'method', 'alpha')}
                info.update(split='test', policy=policy)
                test_rows.append({
                    **info, 'corrected_baseline_method': reference['method'],
                    'corrected_baseline_alpha': reference['alpha'],
                    **_flatten(entry['result']), **_flatten(reference['result'], 'corrected_baseline_'),
                    **_differences(entry['result'], reference['result'], 'corrected_baseline'),
                    'baseline_meaning': 'calibrated_corrected_baseline_at_K200',
                })
                test_subjects.extend(_subject_rows(entry['result'], info, reference['result']))
        tables.update(test_selected_comparison=test_rows, test_per_subject=test_subjects)
    tables['split_draw_coverage'] = coverage_rows
    historical = summary.get('historical_uncalibrated_reference')
    if historical is not None:
        reference_rows = _historical_rows(historical, roster, test is not None)
        if reference_rows:
            tables['historical_uncalibrated_reference'] = reference_rows
    directory = Path(output_dir).resolve()
    paths = {name: directory / (name + '.csv') for name in tables}
    for name, rows in tables.items():
        _write_csv(paths[name], rows)
    return {name: str(path) for name, path in paths.items()}


def _at_k(mapping, k):
    return mapping[k] if k in mapping else mapping[str(k)]


def _choices(selection, policy):
    field = {'baseline_common': 'baseline_choices_common', 'proposed_common': 'common_choices',
             'baseline_individual': 'baseline_choices_individual',
             'proposed_individual': 'individual_choices'}[policy]
    return selection[field]


def _find_cell(jobs, choice):
    matches = [job for job in jobs if job['model_id'] == choice['model_id']
               and job['method'] == choice['method']]
    if len(matches) != 1:
        raise ValueError('selected model/method must identify exactly one validation job')
    cells = [cell for cell in matches[0]['cells'] if cell['k'] == choice['k']
             and cell['alpha'] == choice['alpha']]
    if len(cells) != 1 or cells[0]['macro']['coordinate_rmse_mm'] != choice['macro_rmse_mm']:
        raise ValueError('saved selection differs from its validation score cell')
    return cells[0]


def _subject_rows(cell, info, corrected=None):
    if corrected is not None and set(cell['per_subject']) != set(corrected['per_subject']):
        raise ValueError('calibrated comparisons must contain identical subject sets')
    rows = []
    for subject, metrics in cell['per_subject'].items():
        row = dict(info, subject_id=subject)
        for metric in METRICS:
            value = _finite(metrics[metric], metric, allow_none=metric == 'r2_percent')
            row[metric] = value
            if corrected is not None:
                reference = _finite(corrected['per_subject'][subject][metric], metric,
                                    allow_none=metric == 'r2_percent')
                row['corrected_baseline_' + metric] = reference
                row['delta_vs_corrected_baseline_' + metric] = (
                    None if value is None or reference is None else value - reference)
        if corrected is not None:
            reference = corrected['per_subject'][subject]['coordinate_rmse_mm']
            row['relative_rmse_reduction_vs_corrected_baseline_percent'] = (
                None if reference == 0 else
                100.0 * (reference - metrics['coordinate_rmse_mm']) / reference)
        rows.append(row)
    return rows


def _historical_rows(reference, roster, include_test):
    if not isinstance(reference, Mapping) or not isinstance(reference.get('disclosure'), str):
        raise ValueError('historical uncalibrated reference must include its disclosure')
    if not include_test and reference.get('test'):
        raise ValueError('test historical reference is exported only with completed test reports')
    rows = []
    for split in ('validation', 'test'):
        entries = list(reference.get(split, []))
        if not entries:
            continue
        if len(entries) != len(roster) or {entry['model_id'] for entry in entries} != set(roster):
            raise ValueError('historical reference must contain every report model once per split')
        for entry in entries:
            old = entry['baseline']
            if old.get('k') != 0:
                raise ValueError('historical reference must contain saved uncalibrated K=0 metrics')
            row = {'split': split, 'model_id': entry['model_id'],
                   'source_path': entry['source_path'], 'source_sha256': entry['source_sha256'],
                   'reference_kind': 'historical_uncalibrated_not_recomputed',
                   'query_population': 'previous_v2_queries_differ_from_new_v3_draw_queries',
                   'paired_comparison_to_v3_valid': False,
                   'disclosure': reference['disclosure']}
            # Copy metric aggregates only; old gains/harm counts have no role in v3.
            for aggregate in ('macro', 'pooled', 'seed_sd', 'support_draw_sd'):
                for metric in METRICS:
                    row[aggregate + '_' + metric] = _finite(
                        old[aggregate][metric], aggregate + '.' + metric,
                        allow_none=metric == 'r2_percent')
            rows.append(row)
    return rows
