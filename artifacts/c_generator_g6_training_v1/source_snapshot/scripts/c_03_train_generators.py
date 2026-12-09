"""Manually start/resume G1 -> G2 -> G3, with hourly cooling and quality checks."""
from pathlib import Path
import sys


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manual-run', action='store_true', required=True)
    parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_generator_training import run_training_queue
    run_training_queue(root)


if __name__ == '__main__':
    main()
