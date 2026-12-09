"""Train60 ratio/control jobs, with optional persistent hourly cooling."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true')
    mode.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--hourly-rest', action='store_true',
                        help='Rest600seconds after each3600seconds of active work, across all jobs.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_ratio_utility import preflight, run
    if args.preflight_only:
        contract = preflight(root, hourly_rest=args.hourly_rest)
        print(json.dumps(dict(status='passed', new_training_jobs=len(contract['jobs']),
            mixed_jobs=48, real_control_jobs=12, baseline_results_reused=len(contract['baselines']),
            synthetic_results_reused=len(contract['synthetic_references']), arms=contract['arms'],
            selection_sha256=contract['selection_sha256'], cooling=contract['cooling'],
            training_steps=0, models_constructed=0, signal_arrays_decoded=0,
            test_arrays_accessed=False), indent=2))
    else:
        run(root, hourly_rest=args.hourly_rest)


if __name__ == '__main__':
    main()
