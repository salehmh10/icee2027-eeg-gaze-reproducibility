"""Summarize completed screening or finalist runs; no model/data loading.

Before selecting finalists, inspect all nine experiments and two seeds:
  b_07_summarize_development.py --profile screen --manual-run
After both frozen finalists finish all five seeds:
  b_07_summarize_development.py --profile full --manual-run
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from eeg_gaze.part_b_common import CONFIG_PATH, OUTPUT_ROOT, digest, load_prepared, write_json
from b_06_repeat_finalists import audit_runs, finite_nonnegative, load_verified_selection, require


def aggregate(values, *, nonnegative=True):
    if nonnegative:
        values = [finite_nonnegative(value, 'summary value') for value in values]
    else:
        require(all(isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) for value in values), 'Nonfinite summary value')
        values = [float(value) for value in values]
    return {'mean': statistics.fmean(values), 'population_sd': statistics.pstdev(values),
            'ddof': 0, 'n': len(values), 'values_in_seed_order': values}


def macro_metrics(runs, metric_names, expected_subjects):
    """Check saved equal-subject metrics against saved per-subject scalars."""
    for record in runs:
        metrics = record['best_validation_metrics']
        per_subject = metrics.get('per_subject')
        require(isinstance(per_subject, dict) and set(per_subject) == set(expected_subjects)
                and metrics.get('subject_count') == len(expected_subjects),
                'Saved per-subject metrics differ from the registered validation identities')
        counts = [values.get('sample_count') for values in per_subject.values()]
        require(all(isinstance(count, int) and not isinstance(count, bool) and count > 0 for count in counts)
                and sum(counts) == record['validation_count'],
                'Per-subject validation sample counts are invalid')
        macro = metrics.get('macro_subject')
        require(isinstance(macro, dict), 'Saved equal-subject macro metrics are missing')
        for metric in metric_names:
            value = finite_nonnegative(macro.get(metric), f'macro {metric}')
            expected = statistics.fmean(finite_nonnegative(values.get(metric), f'per-subject {metric}')
                                        for values in per_subject.values())
            require(math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-9),
                    f'Saved macro metric differs from equal-subject arithmetic mean: {metric}')
    return {metric: aggregate([record['best_validation_metrics']['macro_subject'][metric] for record in runs])
            for metric in metric_names}


def uncertainty_metrics(runs):
    values = [record['best_validation_metrics'].get('uncertainty') for record in runs]
    if all(value is None for value in values):
        return None
    require(all(isinstance(value, dict) for value in values),
            'Uncertainty metrics must be present for every seed or for none')
    coverage = [value.get('marginal_95pct_coverage') for value in values]
    require(all(0 <= finite_nonnegative(value, 'marginal interval coverage') <= 1 for value in coverage),
            'Observed marginal interval coverage must lie between zero and one')
    return {
        'gaussian_nll_per_coordinate_px': aggregate(
            [value.get('gaussian_nll_per_coordinate_px') for value in values], nonnegative=False),
        'marginal_95pct_coverage': aggregate(coverage),
        'mean_sigma_mm': aggregate([value.get('mean_sigma_mm') for value in values]),
        'nominal_marginal_coverage': 0.95,
        'interpretation': 'Observed per-coordinate validation coverage, averaged across seeds; not a claim of calibrated uncertainty or joint 2D coverage.',
    }


def metric_cell(summary):
    return f'{summary["mean"]:.4f} +/- {summary["population_sd"]:.4f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('screen', 'full'), default='full',
                        help='screen: all nine experiments/two seeds, no finalist file; full: frozen finalists/five seeds.')
    parser.add_argument('--manual-run', action='store_true', required=True,
                        help='Explicitly verify completed records and write the JSON-only development summary.')
    args = parser.parse_args()
    prepared = load_prepared()
    config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    if args.profile == 'screen':
        experiments = list(config['experiments'])
        selection_sha256 = None
        expected_seeds = [11, 22]
        expected_subjects = prepared['inner_validation_subjects']
        filename = 'screen_summary.json'
    else:
        selection, selection_sha256 = load_verified_selection(config, prepared)
        experiments = selection['selected_experiments']
        expected_seeds = [11, 22, 33, 44, 55]
        expected_subjects = prepared['validation_subjects']
        filename = 'summary.json'
    profile = config['profiles'][args.profile]
    seeds = profile['seeds']
    require(seeds == expected_seeds, 'Summary requires exactly the frozen independent seeds for its profile')
    records, bindings, comparison_binding = audit_runs(
        config, prepared, profile=args.profile, experiments=experiments, selection_sha256=selection_sha256)
    expected_count = 18 if args.profile == 'screen' else 10
    require(len(bindings) == expected_count, f'This profile requires exactly {expected_count} completed compatible runs')
    results = {}
    for experiment in experiments:
        runs = records[experiment]
        require(len(runs) == len(expected_seeds), f'Incomplete independent-seed set: {experiment}')
        require(len({record['parameter_count'] for record in runs}) == 1,
                f'Parameter counts differ across seeds: {experiment}')
        results[experiment] = {
            'model': config['experiments'][experiment]['model'],
            'preprocessing': config['experiments'][experiment]['preprocessing'],
            'seed_order': seeds, 'completed_seed_count': len(seeds),
            'parameter_count': runs[0]['parameter_count'],
            'train_count': runs[0]['train_count'], 'validation_count': runs[0]['validation_count'],
            'validation_subjects': expected_subjects,
            'max_epochs': profile['max_epochs'], 'patience': profile['patience'],
            'best_checkpoint_validation_mse_px2': aggregate(
                [record['best_validation_metrics']['mse_px2'] for record in runs]),
            'best_checkpoint_validation_metrics_mm': {
                metric: aggregate([record['best_validation_metrics'][metric] for record in runs])
                for metric in config['reporting']['metrics_mm']
            },
            'best_checkpoint_macro_subject_metrics_mm': macro_metrics(
                runs, config['reporting']['metrics_mm'], expected_subjects),
            'best_checkpoint_uncertainty': uncertainty_metrics(runs),
            'best_epoch': aggregate([record['best_epoch'] for record in runs]),
            'last_complete_epoch': aggregate([record['last_complete_epoch'] for record in runs]),
            'elapsed_seconds': aggregate([record['elapsed_seconds'] for record in runs]),
        }
    ranked = sorted(experiments, key=lambda name: (
        results[name]['best_checkpoint_validation_mse_px2']['mean'], name))
    ranking = [{'rank': index + 1, 'experiment': name,
                'mean_best_validation_mse_px2': results[name]['best_checkpoint_validation_mse_px2']['mean']}
               for index, name in enumerate(ranked)]
    summary = {
        'schema_version': 1, 'status': 'completed', 'protocol_id': config['protocol_id'],
        'profile': args.profile, 'experiments': experiments,
        'selected_experiments': experiments if args.profile == 'full' else None,
        'completed_run_count': len(bindings), 'seed_order': seeds,
        'comparison_binding': comparison_binding,
        'selection_sha256': selection_sha256, 'prepared_sha256': digest(OUTPUT_ROOT / 'prepared.json'),
        'run_bindings': bindings, 'results': results, 'ranking': ranking,
        'ranking_metric': 'Arithmetic mean of each seed best-checkpoint pooled validation MSE in pixels squared; experiment ID breaks exact ties for display only.',
        'environment': records[experiments[0]][0]['environment'],
        'aggregation': config['reporting']['aggregation_scope'],
        'pooled_interpretation': 'Each validation sample has equal weight within a seed.',
        'macro_subject_interpretation': 'Compute each published subject metric separately, then give subjects equal weight within each seed. Aggregate those per-seed macro values across seeds.',
        'checkpoint_policy': config['training']['checkpoint_policy'],
        'part_a_comparison_caveat': config['reporting']['part_a_comparison_caveat'],
        'screening_caveat': config['reporting']['screening_caveat'],
        'downsampling_caveat': config['reporting']['downsampling_caveat'],
        'gaussian_ablation_caveat': config['reporting']['gaussian_ablation_caveat'],
        'uncertainty_caveat': config['reporting']['uncertainty_caveat'],
        'subject_interpretation': prepared['subject_interpretation'],
        'exact_paper_split_status': 'unverified',
        'metrics_recomputed_from_predictions': False,
        'model_inference_performed': False,
        'test_evaluated': False, 'test_arrays_accessed': False,
    }
    destination = OUTPUT_ROOT / filename
    if destination.exists():
        require(json.loads(destination.read_text(encoding='utf-8')) == summary,
                'Existing summary differs; refuse to replace a frozen development summary')
    else:
        write_json(destination, summary)
    print(f'{args.profile.upper()} development: {len(bindings)} completed runs; {len(seeds)} seeds per experiment.')
    print('Ranked by mean pooled best-checkpoint validation MSE; ties use experiment ID for display only.')
    for title, key in (('Pooled validation metrics', 'best_checkpoint_validation_metrics_mm'),
                       ('Equal-subject macro validation metrics', 'best_checkpoint_macro_subject_metrics_mm')):
        print(title)
        print('Rank | Experiment | Parameters | Mean pooled MSE (px^2) | Coordinate RMSE (mm) | Mean Euclidean error (mm) | Radial RMSE (mm)')
        for index, experiment in enumerate(ranked):
            values = results[experiment][key]
            cells = [metric_cell(values[name])
                     for name in ('coordinate_rmse_mm', 'mean_euclidean_mm', 'radial_rmse_mm')]
            mean_mse = results[experiment]['best_checkpoint_validation_mse_px2']['mean']
            print(' | '.join([str(index + 1), experiment, str(results[experiment]['parameter_count']),
                              f'{mean_mse:.4f}', *cells]))
    uncertain = [name for name in ranked if results[name]['best_checkpoint_uncertainty'] is not None]
    if uncertain:
        print('Observed uncertainty metrics; marginal coverage is a fraction with nominal value 0.95.')
        print('Experiment | Marginal 95% coverage | Mean sigma (mm) | Gaussian NLL per coordinate (pixel units)')
        for experiment in uncertain:
            values = results[experiment]['best_checkpoint_uncertainty']
            cells = [metric_cell(values[name])
                     for name in ('marginal_95pct_coverage', 'mean_sigma_mm', 'gaussian_nll_per_coordinate_px')]
            print(' | '.join([experiment, *cells]))
        print(config['reporting']['uncertainty_caveat'])
    if args.profile == 'screen':
        baseline = config['finalist_selection']['required_baseline']
        candidates = [name for name in ranked if name != baseline]
        lowest = results[candidates[0]]['best_checkpoint_validation_mse_px2']['mean']
        lowest_candidates = [name for name in candidates
                             if results[name]['best_checkpoint_validation_mse_px2']['mean'] == lowest]
        print(f'Mandatory baseline: {baseline}. Lowest mean-MSE non-baseline candidate(s): {", ".join(lowest_candidates)}.')
        print('No finalist decision was written. Review this table, then use B06 --select EXP --manual-run.')
    print(config['reporting']['downsampling_caveat'])
    print(f'Mean +/- population SD (ddof=0); best validation-MSE checkpoints. JSON: {destination}')


if __name__ == '__main__':
    main()
