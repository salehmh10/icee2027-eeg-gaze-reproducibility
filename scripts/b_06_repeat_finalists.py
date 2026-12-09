"""Freeze two finalists, or manually train one independent full-profile seed.

Selection is metadata/checkpoint verification only and starts no training:
  b_06_repeat_finalists.py --select gain_raw --manual-run
Then launch each selected experiment/seed separately:
  b_06_repeat_finalists.py --experiment sf_raw --seed 11 --manual-run
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from eeg_gaze.part_b_common import (
    ROOT, CONFIG_PATH, OUTPUT_ROOT, code_hashes, digest, load_prepared,
    verify_completed_run, write_json,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_nonnegative(value, name):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0, f'Invalid {name}')
    return float(value)


def audit_runs(config, prepared, *, profile, experiments, selection_sha256=None):
    """Require the exact run matrix; check JSON and checkpoint bytes, no inference."""
    profile_config = config['profiles'][profile]
    seeds = profile_config['seeds']
    expected_binding = {
        'profile': profile, 'config_sha256': digest(CONFIG_PATH),
        'prepared_sha256': digest(OUTPUT_ROOT / 'prepared.json'),
        'code_and_protocol_sha256': code_hashes(), 'selection_sha256': selection_sha256,
    }
    expected_paths = {OUTPUT_ROOT / 'runs' / profile / experiment / f'seed_{seed}' / 'run.json'
                      for experiment in experiments for seed in seeds}
    discovered = set((OUTPUT_ROOT / 'runs' / profile).rglob('run.json'))
    require(discovered == expected_paths,
            f'{profile} run matrix is incomplete or contains extra/duplicate records; '
            f'missing={sorted(str(path.relative_to(OUTPUT_ROOT)) for path in expected_paths - discovered)}, '
            f'extra={sorted(str(path.relative_to(OUTPUT_ROOT)) for path in discovered - expected_paths)}')
    fit_key, validation_key = ('inner_fit', 'inner_validation') if profile == 'screen' else ('train', 'validation')
    records, bindings = {}, {}
    reference_environment = None
    for experiment in experiments:
        records[experiment] = []
        spec = config['experiments'][experiment]
        for seed in seeds:
            directory = OUTPUT_ROOT / 'runs' / profile / experiment / f'seed_{seed}'
            record = verify_completed_run(directory, profile=profile, experiment=experiment, seed=seed)
            require(record['comparison_binding'] == expected_binding, f'Incompatible binding: {directory}')
            environment = record.get('environment')
            require(isinstance(environment, dict) and bool(environment), f'Missing runtime provenance: {directory}')
            if reference_environment is None:
                reference_environment = environment
            require(environment == reference_environment, f'Runtime environment differs across runs: {directory}')
            require(record.get('model') == spec['model'] and record.get('preprocessing') == spec['preprocessing'],
                    f'Architecture/preprocessing differs from registry: {directory}')
            require(record.get('max_epochs') == profile_config['max_epochs']
                    and record.get('patience') == profile_config['patience'],
                    f'Epoch/early-stopping protocol differs: {directory}')
            require(record.get('train_count') == prepared['partition_bindings'][fit_key]['sample_count']
                    and record.get('validation_count') == prepared['partition_bindings'][validation_key]['sample_count'],
                    f'Development sample counts differ: {directory}')
            metrics = record['best_validation_metrics']
            require(metrics.get('sample_count') == record['validation_count']
                    and metrics.get('pixels_per_mm') == config['data']['pixels_per_mm'],
                    f'Metric sample count/units differ: {directory}')
            for metric in ('mse_px2', *config['reporting']['metrics_mm']):
                finite_nonnegative(metrics.get(metric), f'{experiment}/{seed}/{metric}')
            best_mse = finite_nonnegative(record.get('best_validation_mse'), 'best validation MSE')
            require(math.isclose(best_mse, metrics['mse_px2'], rel_tol=1e-7, abs_tol=1e-7),
                    f'Selection MSE and best metrics disagree: {directory}')
            history_mse = [finite_nonnegative(row['validation_metrics']['mse_px2'], 'epoch validation MSE')
                           for row in record['history']]
            require(record['best_epoch'] == min(range(len(history_mse)), key=history_mse.__getitem__) + 1,
                    f'Best checkpoint is not the first minimum-MSE epoch: {directory}')
            require(record['last_complete_epoch'] <= record['max_epochs'], f'Epoch budget exceeded: {directory}')
            require(record.get('final_validation_metrics') == record['history'][-1]['validation_metrics'],
                    f'Final metrics differ from the final epoch record: {directory}')
            stale = record['last_complete_epoch'] - record['best_epoch']
            require(record.get('stale_epochs') == stale and 0 <= stale <= record['patience']
                    and (record['last_complete_epoch'] == record['max_epochs'] or stale == record['patience']),
                    f'Completed status lacks a valid budget/early-stopping termination: {directory}')
            records[experiment].append(record)
            relative = (directory / 'run.json').relative_to(ROOT).as_posix()
            bindings[relative] = {'run_json_sha256': digest(directory / 'run.json'),
                                  'best_checkpoint_sha256': record['best_checkpoint_sha256'],
                                  'last_checkpoint_sha256': record['last_checkpoint_sha256']}
    return records, bindings, expected_binding


def selection_payload(config, prepared, candidate, reason):
    baseline = config['finalist_selection']['required_baseline']
    require(candidate in config['experiments'] and candidate != baseline,
            'Select exactly one registered non-baseline candidate; sf_raw is always included')
    experiments = list(config['experiments'])
    records, bindings, comparison_binding = audit_runs(config, prepared, profile='screen', experiments=experiments)
    require(len(bindings) == config['finalist_selection']['required_completed_screen_runs'],
            'All 18 compatible screening runs must complete before finalist selection')
    scores = {name: statistics.fmean(record['best_validation_metrics']['mse_px2'] for record in runs)
              for name, runs in records.items()}
    lowest = min(score for name, score in scores.items() if name != baseline)
    reason = (reason or '').strip()
    require(scores[candidate] == lowest or bool(reason),
            'A written --reason is required when the nominated candidate is not lowest in mean screening MSE')
    if not reason:
        reason = 'Lowest mean screen validation MSE among registered non-baseline candidates.'
    return {
        'schema_version': 1, 'status': 'selected', 'protocol_id': config['protocol_id'],
        'selected_experiments': [baseline, candidate], 'reason': reason,
        'selection_metric': config['training']['selection_metric'],
        'screen_mean_best_validation_mse_px2': scores,
        'screen_environment': records[baseline][0]['environment'],
        'comparison_binding': comparison_binding,
        'config_sha256': comparison_binding['config_sha256'],
        'prepared_sha256': comparison_binding['prepared_sha256'],
        'code_and_protocol_sha256': comparison_binding['code_and_protocol_sha256'],
        'screen_run_bindings': bindings,
        'test_evaluated': False, 'test_arrays_accessed': False,
    }


def load_verified_selection(config, prepared):
    path = OUTPUT_ROOT / 'finalist_selection.json'
    selected = json.loads(path.read_text(encoding='utf-8'))
    choices = selected.get('selected_experiments', [])
    require(isinstance(choices, list) and len(choices) == 2
            and choices[0] == config['finalist_selection']['required_baseline'],
            'Finalist selection must contain sf_raw and one different candidate')
    expected = selection_payload(config, prepared, choices[1], selected.get('reason'))
    require(selected == expected, 'Frozen finalist selection or its screen-run evidence changed')
    return selected, digest(path)


def select_main():
    parser = argparse.ArgumentParser(description='Freeze two finalists after all 18 compatible screening runs.')
    parser.add_argument('--select', required=True, metavar='EXPERIMENT')
    parser.add_argument('--reason', help='Required when selecting a candidate other than lowest mean screen MSE.')
    parser.add_argument('--manual-run', action='store_true', required=True)
    args = parser.parse_args()
    prepared = load_prepared()
    config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    selection = selection_payload(config, prepared, args.select, args.reason)
    destination = OUTPUT_ROOT / 'finalist_selection.json'
    if destination.exists():
        require(json.loads(destination.read_text(encoding='utf-8')) == selection,
                'A different finalist selection already exists; refuse to overwrite the frozen decision')
        print(f'Identical finalist selection already exists: {destination}')
        return
    require(not (OUTPUT_ROOT / 'runs' / 'full').exists(),
            'Full-profile artifacts already exist without a frozen selection; refuse retrospective selection')
    write_json(destination, selection)
    print(f'Frozen finalists: {", ".join(selection["selected_experiments"])}')
    print(f'Selection only; no training started. Evidence: {destination}')


if __name__ == '__main__':
    if any(argument == '--select' or argument.startswith('--select=') for argument in sys.argv[1:]):
        select_main()
    else:
        from eeg_gaze.part_b_training import main
        main(default_profile='full', require_finalist=True)
