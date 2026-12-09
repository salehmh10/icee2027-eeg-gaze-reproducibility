"""Train/resume proposal 1 (G6), or run explicit read-only/speed checks."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true')
    mode.add_argument('--preflight-only', action='store_true')
    mode.add_argument('--benchmark-only', action='store_true', help='Random tensors; ZERO optimizer updates')
    parser.add_argument('--hourly-rest', action='store_true', help='3600/600 cooling is always enabled for training')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'src'))
    from eeg_gaze.c_generator_g6_training import preflight, run_training_queue
    if args.preflight_only:
        print(json.dumps(preflight(root), indent=2))
    elif args.benchmark_only:
        from eeg_gaze.c_generator_g6_benchmark import benchmark
        print(json.dumps(benchmark(root), indent=2))
    else:
        run_training_queue(root)


if __name__ == '__main__':
    main()
