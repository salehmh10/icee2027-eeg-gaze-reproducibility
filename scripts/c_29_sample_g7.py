"""G7: evaluate 500 validation signals, then build the same-checkpoint TRAIN bank."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--manual-run', action='store_true')
    action.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--mode', choices=('validation', 'production'), default='validation')
    parser.add_argument('--checkpoint', default='best_denoising.pt')
    parser.add_argument('--hourly-rest', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_generator_g7_sampling import readiness, run
    try:
        result = (readiness if args.preflight_only else run)(root, args.checkpoint,
            mode=args.mode, hourly_rest=args.hourly_rest)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f'G7 sampling not started/completed: {exc}\n')
    except KeyboardInterrupt:
        parser.exit(130, 'Interrupted. Committed batches are safe; rerun the identical command to resume.\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
