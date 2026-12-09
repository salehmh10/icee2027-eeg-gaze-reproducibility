"""Pure, complete-cell B+ result aggregation and validation-only selection.

No file IO, dataset loading, fitting, or inference is performed. Undefined R2
propagates to null instead of dropping a subject/seed/draw. Other nonfinite
metrics are errors. Candidate selection accepts validation jobs only.
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np

from .research_bplus_math import select_from_scores


METRICS = (
    'coordinate_rmse_mm', 'mean_euclidean_mm', 'mean_angular_error_deg',
    'r2_percent', 'hit_rate_25mm_percent', 'hit_rate_50mm_percent',
    'hit_rate_100mm_percent', 'mse_mm2',
)
DEFAULT_METHOD_ORDER = ('bias', 'axis_affine', 'full_affine', 'feature_ridge')
_RMSE = METRICS.index('coordinate_rmse_mm')
_MSE = METRICS.index('mse_mm2')
_R2 = METRICS.index('r2_percent')


def _number(value, name, minimum=0):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value < minimum):
        raise ValueError(f'{name} must be a finite real number >= {minimum}')
    return float(value)


def _unique(values, name, integer=False):
    if isinstance(values, (str, bytes)):
        raise ValueError(f'{name} must be a nonempty sequence, not a string')
    result = list(values)
    if not result:
        raise ValueError(f'{name} must be nonempty')
    for value in result:
        valid = (isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))
                 and value > 0) if integer else (isinstance(value, str) and bool(value.strip()))
        if not valid:
            raise ValueError(f'{name} contains an invalid entry')
    if len(set(result)) != len(result):
        raise ValueError(f'{name} must not contain duplicates')
    return [int(value) for value in result] if integer else result


def _seed_list(values):
    if isinstance(values, (str, bytes)):
        raise ValueError('seeds must be a nonempty sequence')
    seeds = list(values)
    if not seeds or any(isinstance(seed, (bool, np.bool_)) or not (
            isinstance(seed, Integral) or (isinstance(seed, str) and seed.strip())) for seed in seeds):
        raise ValueError('seeds must contain integer or nonempty string identifiers')
    if len(set(seeds)) != len(seeds):
        raise ValueError('seeds must not contain duplicates')
    return [int(seed) if isinstance(seed, Integral) else seed for seed in seeds]


def _metric_array(values, name, shape):
    raw = np.asarray(values)
    if raw.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be numeric arrays; use NaN only for undefined R2')
    result = np.asarray(raw, dtype=np.float64)
    if result.shape != shape:
        raise ValueError(f'{name} has shape {result.shape}; expected {shape}')
    for index, metric in enumerate(METRICS):
        column = result[..., index]
        if index == _R2:
            if np.isinf(column).any() or np.any(column > 100 + 1e-8):
                raise ValueError(f'{name}: R2 must be <=100 or NaN when undefined')
        elif not np.isfinite(column).all() or np.any(column < 0):
            raise ValueError(f'{name}: {metric} must be finite and nonnegative')
        if metric.startswith('hit_rate_') and np.any(column > 100):
            raise ValueError(f'{name}: hit rates must be between 0 and 100 percent')
    if not np.allclose(result[..., _RMSE] ** 2, result[..., _MSE], rtol=1e-7, atol=1e-9):
        raise ValueError(f'{name}: coordinate RMSE squared must equal coordinate MSE')
    return result


def _metric_dict(values):
    return {metric: None if np.isnan(value) else float(value)
            for metric, value in zip(METRICS, values, strict=True)}


def _aggregate(values, subjects, counts, pooled_sst):
    """values has axes subject, support draw, seed, metric."""
    weights = counts / counts.sum()
    pooled = np.tensordot(weights, values, axes=(0, 0))
    # RMSE must be recomputed from pooled squared errors for each draw/seed,
    # and only THEN averaged over draws/seeds.
    pooled[..., _RMSE] = np.sqrt(pooled[..., _MSE])
    if pooled_sst == 0:
        pooled[..., _R2] = np.nan
    else:
        pooled[..., _R2] = 100.0 * (1.0 - 2.0 * counts.sum() * pooled[..., _MSE] / pooled_sst)
    per_subject = np.mean(values, axis=(1, 2))
    by_seed = np.mean(values, axis=(0, 1))
    by_draw = np.mean(values, axis=(0, 2))
    return {
        'macro': _metric_dict(np.mean(per_subject, axis=0)),
        'pooled': _metric_dict(np.mean(pooled, axis=(0, 1))),
        'per_subject': {subject: _metric_dict(row) for subject, row in zip(subjects, per_subject, strict=True)},
        'seed_sd': _metric_dict(np.std(by_seed, axis=0, ddof=0)),
        'support_draw_sd': _metric_dict(np.std(by_draw, axis=0, ddof=0)),
        'standard_deviation_ddof': 0,
    }


def _paired(summary, baseline, subjects):
    baseline_rmse = baseline['macro']['coordinate_rmse_mm']
    calibrated_rmse = summary['macro']['coordinate_rmse_mm']
    improvements = {}
    deltas = {}
    harmed = []
    for subject in subjects:
        before = baseline['per_subject'][subject]['coordinate_rmse_mm']
        after = summary['per_subject'][subject]['coordinate_rmse_mm']
        deltas[subject] = after - before
        improvements[subject] = None if before == 0 else 100.0 * (before - after) / before
        if after > before:
            harmed.append(subject)
    summary.update({
        'relative_rmse_reduction_percent': None if baseline_rmse == 0 else
            100.0 * (baseline_rmse - calibrated_rmse) / baseline_rmse,
        'per_subject_relative_rmse_reduction_percent': improvements,
        'per_subject_rmse_change_mm': deltas,
        'harmed_subject_count': len(harmed),
        'harmed_subject_ids': harmed,
        'harmed_subject_percent': 100.0 * len(harmed) / len(subjects),
        'harm_definition': 'subject_mean_coordinate_RMSE_strictly_exceeds_same_query_baseline',
    })


def summarize_job(meta, scores, baseline_scores):
    """Aggregate one complete model/method/split job without missing cells.

    Required metadata: model_id, method, split, ks, alphas, subjects, seeds,
    query_counts, pooled_target_sst_mm2. ``scores`` axes are K, alpha, subject,
    support draw, seed, metric. Baseline axes are subject, seed, metric. If
    ``support_draw_count`` occurs in metadata, the draw dimension must match.
    Target SST sums both separately centered coordinate variances in mm^2.
    """
    if not isinstance(meta, Mapping):
        raise ValueError('meta must be a mapping')
    for field in ('model_id', 'method', 'split'):
        if not isinstance(meta.get(field), str) or not meta[field].strip():
            raise ValueError(f'meta.{field} must be a nonempty string')
    if meta['split'] not in ('validation', 'test'):
        raise ValueError('split must be validation or test')
    ks = _unique(meta['ks'], 'ks', integer=True)
    subjects = _unique(meta['subjects'], 'subjects')
    seeds = _seed_list(meta['seeds'])
    alphas = [_number(alpha, 'alpha') for alpha in meta['alphas']]
    if not alphas or len(set(alphas)) != len(alphas):
        raise ValueError('alphas must be nonempty and unique')
    counts_raw = list(meta['query_counts'])
    if len(counts_raw) != len(subjects) or any(
            isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral) or count <= 0
            for count in counts_raw):
        raise ValueError('query_counts must be one positive integer per subject')
    counts = np.asarray(counts_raw, dtype=np.float64)
    pooled_sst = _number(meta['pooled_target_sst_mm2'], 'pooled_target_sst_mm2')
    raw = np.asarray(scores)
    if raw.ndim != 6 or raw.shape[3] < 1:
        raise ValueError('scores must have six axes K, alpha, subject, draw, seed, metric')
    draws = raw.shape[3]
    if 'support_draw_count' in meta and meta['support_draw_count'] != draws:
        raise ValueError('score support-draw dimension does not match metadata')
    shape = (len(ks), len(alphas), len(subjects), draws, len(seeds), len(METRICS))
    values = _metric_array(scores, 'scores', shape)
    base_values = _metric_array(baseline_scores, 'baseline_scores', (len(subjects), len(seeds), len(METRICS)))
    baseline = _aggregate(base_values[:, None, :, :], subjects, counts, pooled_sst)
    baseline.update({'k': 0, 'alpha': None})
    _paired(baseline, baseline, subjects)
    cells = []
    for k_index, k in enumerate(ks):
        for alpha_index, alpha in enumerate(alphas):
            summary = _aggregate(values[k_index, alpha_index], subjects, counts, pooled_sst)
            summary.update({'k': k, 'alpha': alpha})
            _paired(summary, baseline, subjects)
            cells.append(summary)
    return {
        'model_id': meta['model_id'], 'method': meta['method'], 'split': meta['split'],
        'ks': ks, 'alphas': alphas, 'subjects': subjects, 'seeds': seeds,
        'query_counts': [int(count) for count in counts_raw],
        'pooled_target_sst_mm2': pooled_sst, 'support_draw_count': draws,
        'metrics': list(METRICS), 'cells': cells, 'baseline': baseline,
        'macro_policy': 'equal_subject_weight_after_equal_draw_and_seed_average',
        'pooled_policy': 'recompute_RMSE_and_R2_from_query_counts_and_MSE_per_draw_seed_then_average',
        'undefined_policy': 'undefined_R2_propagates_to_null_without_dropping_cells',
        'uncertainty_policy': 'population_SD_describes_seed_or_support_draw_variation_not_independent_subject_CI',
    }


def select_validation(jobs, expected_roster, expected_ks, method_order=None, expected_methods=None):
    """Freeze method/alpha and K choices from complete validation summaries.

    ``expected_methods`` can map every model ID to its exact supported methods.
    By default, all three output methods are required for every model, and a
    feature job is allowed when present. The workflow should pass the explicit
    availability mapping to detect a missing feature job as well.
    """
    roster = _unique(expected_roster, 'expected_roster')
    ks = sorted(_unique(expected_ks, 'expected_ks', integer=True))
    order = _unique(DEFAULT_METHOD_ORDER if method_order is None else method_order, 'method_order')
    ranks = {method: index for index, method in enumerate(order)}
    rows = list(jobs)
    if not rows or any(not isinstance(job, Mapping) for job in rows):
        raise ValueError('jobs must be a nonempty sequence of complete summaries')
    by_model = {model: {} for model in roster}
    population = None
    for job in rows:
        if job.get('split') != 'validation':
            raise ValueError('selection accepts validation jobs only; test may never select hyperparameters or K')
        model, method = job.get('model_id'), job.get('method')
        if model not in by_model or method not in ranks:
            raise ValueError('unexpected model or calibration method')
        if method in by_model[model]:
            raise ValueError('duplicate model/method job')
        if sorted(_unique(job['ks'], 'job.ks', integer=True)) != ks:
            raise ValueError('every selection job must cover the complete expected K grid')
        subjects = _unique(job['subjects'], 'job.subjects')
        counts = list(job['query_counts'])
        if len(counts) != len(subjects):
            raise ValueError('query count and subject metadata differ')
        signature = (tuple(zip(subjects, counts, strict=True)), job['support_draw_count'],
                     job['pooled_target_sst_mm2'])
        if population is None:
            population = signature
        elif population != signature:
            raise ValueError('selection jobs must use identical validation subjects, query counts and support draws')
        alphas = [_number(value, 'job.alpha') for value in job['alphas']]
        if not alphas or len(set(alphas)) != len(alphas):
            raise ValueError('job alphas must be nonempty and unique')
        expected_cells = {(k, alpha) for k in ks for alpha in alphas}
        actual = {}
        for cell in job['cells']:
            k, alpha = cell['k'], cell['alpha']
            if isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral):
                raise ValueError('cell K must be an integer')
            alpha = _number(alpha, 'cell.alpha')
            key = (int(k), alpha)
            if key not in expected_cells or key in actual:
                raise ValueError('duplicate or unexpected score cell')
            score = _number(cell['macro']['coordinate_rmse_mm'], 'cell macro RMSE')
            actual[key] = {
                'model_id': model, 'k': int(k), 'method': method, 'alpha': alpha,
                'macro_rmse_mm': score,
            }
        if set(actual) != expected_cells:
            raise ValueError('selection job has missing K/alpha score cells')
        by_model[model][method] = {'job': job, 'choices': actual}
    if expected_methods is not None:
        if not isinstance(expected_methods, Mapping) or set(expected_methods) != set(roster):
            raise ValueError('expected_methods must name every and only the expected models')
        methods = {model: set(_unique(expected_methods[model], f'expected_methods[{model}]')) for model in roster}
    else:
        required_output = set(DEFAULT_METHOD_ORDER[:3])
        methods = {model: required_output | ({'feature_ridge'} if 'feature_ridge' in by_model[model] else set())
                   for model in roster}
    chosen = {}
    scores = {}
    for model in roster:
        if set(by_model[model]) != methods[model]:
            raise ValueError(f'incomplete method roster for {model}: expected {sorted(methods[model])}')
        if not methods[model] or not methods[model] <= set(order):
            raise ValueError('expected methods must be nonempty and present in method_order')
        seeds = None
        baseline = None
        candidates = []
        for entry in by_model[model].values():
            job = entry['job']
            seed_signature = tuple(_seed_list(job['seeds']))
            if seeds is None:
                seeds, baseline = seed_signature, job['baseline']
            elif seeds != seed_signature or baseline != job['baseline']:
                raise ValueError('methods for a model must have identical seeds and same-query baseline')
            candidates.extend(entry['choices'].values())
        chosen[model] = {}
        scores[model] = {}
        for k in ks:
            best = min((candidate for candidate in candidates if candidate['k'] == k),
                       key=lambda candidate: (candidate['macro_rmse_mm'], ranks[candidate['method']], candidate['alpha']))
            chosen[model][k] = best
            scores[model][k] = best['macro_rmse_mm']
    selected = select_from_scores(scores)
    selected.update({
        'split_used_for_selection': 'validation', 'expected_roster': roster, 'candidate_ks': ks,
        'method_order': order, 'chosen_by_k': chosen,
        'common_choices': {model: chosen[model][selected['common_k']] for model in roster},
        'individual_choices': {model: chosen[model][selected['model_k'][model]] for model in roster},
        'method_alpha_tie_break': 'simpler_method_by_declared_order_then_smaller_alpha_for_exact_ties',
        'selection_disclosure': 'Method, alpha, shared K and model-specific K selected on validation only; '
                                'development optima are not unbiased held-out performance estimates.',
        'test_policy': 'Evaluate only same-query K=0 and the frozen common/individual choices; '
                       'never reselect settings using test errors.',
    })
    return selected
