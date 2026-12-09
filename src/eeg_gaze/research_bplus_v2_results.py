"""Validation-only v2 selection and derived reports; no fitting or inference.

The corrected baseline is selected on validation at the *same K* as each
proposed policy. Its separately optimal K is preserved for disclosure, never
substituted into the paired comparison. Importing this module performs no IO.
"""
from __future__ import annotations

import csv
import math
import os
from collections.abc import Mapping
from pathlib import Path
import tempfile

from .research_bplus_results import METRICS, select_validation, summarize_job


__all__ = ['METRICS', 'summarize_job', 'choose_validation', 'export_reports']
_RMSE = 'coordinate_rmse_mm'
_POLICIES = ('baseline_common', 'proposed_common',
             'baseline_individual', 'proposed_individual')
_AGGREGATES = ('macro', 'pooled', 'seed_sd', 'support_draw_sd')


def _at_k(mapping, k):
    """Accept both in-memory integer keys and saved JSON string keys."""
    if k in mapping:
        return mapping[k]
    return mapping[str(k)]


def _roster(prepared):
    rows = prepared['roster']
    return [row['model_id'] if isinstance(row, Mapping) else row for row in rows]


def choose_validation(jobs, prepared):
    """Select v2 and matched-K corrected-baseline settings on validation only.

    ``prepared`` supplies ``roster``, ``expected_methods`` and a ``config``
    containing ``calibration_budgets``, ``method_order`` and
    ``baseline_method_order``. Optional declared subjects/repeats/alpha grids
    are checked, so metadata cannot silently shrink a completed experiment.
    The return retains the original v1 selection fields and adds matched-K
    baseline choices plus the baseline's independently selected full curves.
    """
    config = prepared['config']
    roster = _roster(prepared)
    declared_count = config.get('expected_counts', {}).get('report_rows')
    if declared_count is not None and len(roster) != declared_count:
        raise ValueError('prepared roster does not contain all declared report models')
    expected = prepared.get('expected_methods', config.get('expected_methods'))
    if not isinstance(expected, Mapping):
        raise ValueError('prepared.expected_methods must explicitly declare every model variant')
    rows = list(jobs)
    baseline_order = list(config['baseline_method_order'])
    if (not baseline_order or len(set(baseline_order)) != len(baseline_order)
            or not set(baseline_order) <= set(config['method_order'])):
        raise ValueError('baseline_method_order must be unique, nonempty and contained in method_order')
    baseline_methods = {model: [method for method in baseline_order
                                if method in expected.get(model, ())] for model in roster}
    if any(not methods for methods in baseline_methods.values()):
        raise ValueError('each model must have at least one corrected baseline method')
    declared_subjects = config.get('expected_subjects', {}).get('validation')
    partition = prepared.get('partitions', {}).get('validation')
    if partition:
        if declared_subjects is not None and set(partition) != set(declared_subjects):
            raise ValueError('prepared partition must contain all declared validation subjects')
        declared_subjects = list(partition)
    for job in rows:
        if declared_subjects is not None and set(job['subjects']) != set(declared_subjects):
            raise ValueError('all declared validation subjects must be present in every job')
        if partition:
            counts = [partition[subject]['query_count'] for subject in job['subjects']]
            if list(job['query_counts']) != counts:
                raise ValueError('validation query counts differ from the prepared partition')
        if ('support_repeats' in config
                and job['support_draw_count'] != config['support_repeats']):
            raise ValueError('every job must contain all declared support repeats')
        if ('regularization_grid' in config
                and sorted(job['alphas']) != sorted(config['regularization_grid'])):
            raise ValueError('every job must contain the complete regularization grid')
    proposed = select_validation(
        rows, roster, config['calibration_budgets'],
        method_order=config['method_order'], expected_methods=expected,
    )
    baseline = select_validation(
        [job for job in rows if job['method'] in baseline_methods[job['model_id']]],
        roster, config['calibration_budgets'], method_order=baseline_order,
        expected_methods=baseline_methods,
    )
    proposed.update({
        'baseline_choices_common': {
            model: _at_k(baseline['chosen_by_k'][model], proposed['common_k'])
            for model in roster},
        'baseline_choices_individual': {
            model: _at_k(baseline['chosen_by_k'][model], proposed['model_k'][model])
            for model in roster},
        'baseline_selection': baseline,
        'comparison_policy': {
            'baseline_methods': baseline_methods,
            'baseline_selection_split': 'validation',
            'paired_k': 'corrected_baseline_uses_the_proposed_common_or_individual_K',
            'baseline_method_alpha': 'best_declared_baseline_method_and_alpha_at_that_K_on_validation',
            'independent_baseline_optima': 'retained_in_baseline_selection_for_disclosure_only',
            'test_selection': 'never_select_methods_regularization_or_K_from_test_scores',
            'weights': 'equal_validation_subjects_then_equal_report_models',
        },
    })
    return proposed


def _finite(value, label, allow_none=False):
    if allow_none and value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be finite or explicitly undefined R2')
    return value


def _flatten(cell, prefix=''):
    flat = {}
    for aggregate in _AGGREGATES:
        for metric in METRICS:
            value = cell[aggregate][metric]
            flat[f'{prefix}{aggregate}_{metric}'] = _finite(
                value, f'{aggregate}.{metric}', allow_none=metric == 'r2_percent')
    for field in ('relative_rmse_reduction_percent', 'harmed_subject_count',
                  'harmed_subject_percent'):
        if field in cell:
            flat[prefix + field] = cell[field]
    if 'harmed_subject_ids' in cell:
        flat[prefix + 'harmed_subject_ids'] = '|'.join(cell['harmed_subject_ids'])
    return flat


def _differences(result, reference, label):
    differences = {}
    for metric in METRICS:
        value = result['macro'][metric]
        before = reference['macro'][metric]
        differences[f'delta_vs_{label}_{metric}'] = (
            None if value is None or before is None else value - before)
    before = reference['macro'][_RMSE]
    differences[f'relative_rmse_reduction_vs_{label}_percent'] = (
        None if before == 0 else 100.0 * (before - result['macro'][_RMSE]) / before)
    return differences


def _find_cell(jobs, choice):
    matches = [job for job in jobs if job['model_id'] == choice['model_id']
               and job['method'] == choice['method']]
    if len(matches) != 1:
        raise ValueError('selected model/method does not identify exactly one validation job')
    job = matches[0]
    cells = [cell for cell in job['cells'] if cell['k'] == choice['k']
             and cell['alpha'] == choice['alpha']]
    if len(cells) != 1:
        raise ValueError('selected K/alpha does not identify exactly one validation cell')
    cell = cells[0]
    if cell['macro'][_RMSE] != choice['macro_rmse_mm']:
        raise ValueError('saved selection score differs from its validation cell')
    return cell, job['baseline']


def _choices(selection, policy):
    field = {'baseline_common': 'baseline_choices_common',
             'proposed_common': 'common_choices',
             'baseline_individual': 'baseline_choices_individual',
             'proposed_individual': 'individual_choices'}[policy]
    return selection[field]


def _check_choice(entry, choice):
    if any(entry[field] != choice[field] for field in ('model_id', 'k', 'method', 'alpha')):
        raise ValueError('test table does not match the frozen validation choice')
    if any(entry['result'][field] != choice[field] for field in ('k', 'alpha')):
        raise ValueError('test result cell differs from the frozen validation K/alpha')
    if entry['baseline'].get('k') != 0:
        raise ValueError('test comparison requires a K=0 baseline')


def _subject_rows(cell, baseline, info, corrected=None):
    rows = []
    if set(cell['per_subject']) != set(baseline['per_subject']):
        raise ValueError('result and same-query K=0 baseline subject sets differ')
    if corrected is not None and set(cell['per_subject']) != set(corrected['per_subject']):
        raise ValueError('proposed and corrected baseline subject sets differ')
    for subject, metrics in cell['per_subject'].items():
        before = baseline['per_subject'][subject]
        row = dict(info, subject_id=subject)
        for metric in METRICS:
            row[metric] = metrics[metric]
            row[f'k0_{metric}'] = before[metric]
            row[f'delta_vs_k0_{metric}'] = (None if metrics[metric] is None or before[metric] is None
                                            else metrics[metric] - before[metric])
            if corrected is not None:
                reference = corrected['per_subject'][subject][metric]
                row[f'corrected_baseline_{metric}'] = reference
                row[f'delta_vs_corrected_baseline_{metric}'] = (
                    None if metrics[metric] is None or reference is None else metrics[metric] - reference)
        row['relative_rmse_reduction_vs_k0_percent'] = (
            None if before[_RMSE] == 0 else 100.0 * (before[_RMSE] - metrics[_RMSE]) / before[_RMSE])
        if corrected is not None:
            reference_rmse = corrected['per_subject'][subject][_RMSE]
            row['relative_rmse_reduction_vs_corrected_baseline_percent'] = (
                None if reference_rmse == 0 else
                100.0 * (reference_rmse - metrics[_RMSE]) / reference_rmse)
        rows.append(row)
    return rows


def _write_csv(path, rows):
    if not rows:
        raise ValueError('cannot export an empty result table')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='',
                                         dir=path.parent, suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='raise')
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def export_reports(summary, selection, test, output_dir):
    """Export supplied saved summaries only, without reading data or fitting.

    ``summary['jobs']`` contains validation job summaries. Optional ``test``
    supplies ``tables`` with the four frozen policy names, each a list of
    ``{model_id, k, method, alpha, baseline, result}`` records. Returns paths to
    derived CSVs. Undefined R2 and zero-denominator percentages remain blank.
    Every table is assembled and checked before any report file is written.
    """
    jobs = list(summary['jobs'])
    if not jobs or any(job.get('split') != 'validation' for job in jobs):
        raise ValueError('validation reports require validation jobs only')
    if selection.get('split_used_for_selection') != 'validation':
        raise ValueError('reports require frozen validation choices')
    roster = list(selection['expected_roster'])
    if set(job['model_id'] for job in jobs) != set(roster):
        raise ValueError('validation summary and selection rosters differ')
    curves, subject_curves = [], []
    for job in jobs:
        for cell in job['cells']:
            info = {'split': 'validation', 'model_id': job['model_id'], 'method': job['method'],
                    'k': cell['k'], 'alpha': cell['alpha']}
            curves.append({**info, **_flatten(cell), **_flatten(job['baseline'], 'k0_'),
                           **_differences(cell, job['baseline'], 'k0')})
            subject_curves.extend(_subject_rows(cell, job['baseline'], info))
    paired = []
    for scope in ('common', 'individual'):
        for model in roster:
            choice = _choices(selection, 'proposed_' + scope)[model]
            reference_choice = _choices(selection, 'baseline_' + scope)[model]
            if choice['k'] != reference_choice['k']:
                raise ValueError('corrected baseline comparison must use the proposed policy K')
            cell, base = _find_cell(jobs, choice)
            corrected, other_base = _find_cell(jobs, reference_choice)
            if base != other_base:
                raise ValueError('paired validation methods must have identical same-query K=0 baselines')
            paired.append({
                'policy': scope, 'model_id': model, 'k': choice['k'],
                'proposed_method': choice['method'], 'proposed_alpha': choice['alpha'],
                'corrected_baseline_method': reference_choice['method'],
                'corrected_baseline_alpha': reference_choice['alpha'],
                **_flatten(cell, 'proposed_'), **_flatten(corrected, 'corrected_baseline_'),
                **_flatten(base, 'k0_'), **_differences(cell, base, 'k0'),
                **_differences(cell, corrected, 'corrected_baseline'),
            })
    common_curve = [{
        'k': k, 'proposed_mean_model_macro_rmse_mm': _at_k(selection['common_curve'], k),
        'corrected_baseline_mean_model_macro_rmse_mm':
            _at_k(selection['baseline_selection']['common_curve'], k),
        'proposed_common_k_selected': k == selection['common_k'],
        'independently_optimal_baseline_common_k': k == selection['baseline_selection']['common_k'],
    } for k in selection['candidate_ks']]
    tables = {'validation_curves': curves, 'validation_per_subject': subject_curves,
              'validation_selected_comparison': paired, 'validation_common_curve': common_curve}
    if test is not None:
        source_tables = test['tables']
        if set(source_tables) != set(_POLICIES):
            raise ValueError('test summary must contain all four frozen comparison policies')
        indexed = {}
        for policy in _POLICIES:
            entries = list(source_tables[policy])
            if (len(entries) != len(roster)
                    or {entry['model_id'] for entry in entries} != set(roster)):
                raise ValueError('every test policy must contain each report model exactly once')
            indexed[policy] = {entry['model_id']: entry for entry in entries}
            for entry in entries:
                _check_choice(entry, _choices(selection, policy)[entry['model_id']])
        test_rows, test_subjects = [], []
        for policy in _POLICIES:
            scope = policy.rsplit('_', 1)[1]
            for model in roster:
                entry = indexed[policy][model]
                reference = indexed['baseline_' + scope][model]
                if entry['k'] != reference['k']:
                    raise ValueError('test comparisons must use identical calibration budgets')
                if any(indexed[other][model]['baseline'] != entry['baseline'] for other in _POLICIES):
                    raise ValueError('test policies must use identical same-query K=0 baselines')
                info = {key: entry[key] for key in ('model_id', 'k', 'method', 'alpha')}
                info.update(split='test', policy=policy)
                test_rows.append({
                    **info, 'corrected_baseline_method': reference['method'],
                    'corrected_baseline_alpha': reference['alpha'],
                    **_flatten(entry['result']), **_flatten(entry['baseline'], 'k0_'),
                    **_flatten(reference['result'], 'corrected_baseline_'),
                    **_differences(entry['result'], entry['baseline'], 'k0'),
                    **_differences(entry['result'], reference['result'], 'corrected_baseline'),
                })
                test_subjects.extend(_subject_rows(entry['result'], entry['baseline'], info,
                                                   corrected=reference['result']))
        tables.update(test_selected_comparison=test_rows, test_per_subject=test_subjects)
    directory = Path(output_dir).resolve()
    paths = {name: directory / (name + '.csv') for name in tables}
    for name, rows in tables.items():
        _write_csv(paths[name], rows)
    return {name: str(path) for name, path in paths.items()}
