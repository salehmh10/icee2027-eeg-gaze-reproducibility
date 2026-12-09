"""Generate/resume four selected banks, optionally resting 10 minutes each hour."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true')
    mode.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--samples-per-model', type=int, choices=(9656, 13793), default=None)
    parser.add_argument('--hourly-rest', action='store_true',
                        help='Rest 600 seconds after each 3600 seconds of work, across all four models.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_synthetic_banks import preflight, run
    if args.preflight_only:
        contract = preflight(root, args.samples_per_model, hourly_rest=args.hourly_rest)
        print(json.dumps(dict(status='passed', candidates=contract['candidates'],
            samples_per_model=contract['samples_per_model'],
            estimate=contract['estimate'], training_steps=0, models_constructed=0,
            source_arrays_loaded=0, cooling_policy=contract['cooling_policy']), indent=2))
    else:
        run(root, args.samples_per_model, hourly_rest=args.hourly_rest)


if __name__ == '__main__':
    main()
