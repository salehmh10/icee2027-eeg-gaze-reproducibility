"""Generate matched 500-case G8 evaluation banks; no training or metric evaluation."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true')
    mode.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--variant', choices=('all','g8_spectral','g8_memory','g8_statistics'), default='all')
    parser.add_argument('--checkpoint', default='best_flow.pt')
    parser.add_argument('--hourly-rest', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'src'))
    from eeg_gaze.c_generator_g8_sampling import readiness, run
    if args.preflight_only:
        print(json.dumps(readiness(root,args.variant,args.checkpoint,hourly_rest=args.hourly_rest),indent=2))
    else:
        run(root,args.variant,args.checkpoint,hourly_rest=args.hourly_rest)


if __name__ == '__main__':
    main()
