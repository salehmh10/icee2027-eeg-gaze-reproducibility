"""Start/resume both G5 variants, or perform bounded checks without training."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true')
    mode.add_argument('--preflight-only', action='store_true')
    mode.add_argument('--benchmark-only', action='store_true',
                      help='Synthetic forward/backward timing only: zero optimizer updates')
    parser.add_argument('--hourly-rest', action='store_true',
                        help='Explicit acknowledgement; hourly 600-second rest is always enabled for training')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_generator_g5_training import preflight, run_training_queue, benchmark
    if args.preflight_only:
        print(json.dumps(preflight(root), indent=2, ensure_ascii=False))
    elif args.benchmark_only:
        print(json.dumps(benchmark(root), indent=2, ensure_ascii=False))
    else:
        run_training_queue(root)


if __name__ == '__main__':
    main()
