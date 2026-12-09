"""Prepare a bounded C pilot report for ONE generator, only after manual invocation.

Requires completed C normalization. Defaults: 3 warmup + 10 measured updates,
then 1 warmup + 10 measured single denoiser forward calls, with no more updates.
Does not start full training or evaluation.
Authored without running this script, including --help or import checks.
"""
from pathlib import Path
import sys


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manual-run', action='store_true', required=True)
    parser.add_argument('--model', choices=('g1', 'g2', 'g3'), required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--train-subset-size', type=int)
    parser.add_argument('--warmup-steps', type=int)
    parser.add_argument('--measured-steps', type=int)
    parser.add_argument('--forward-repeats', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--precision', choices=('float32', 'float16', 'bfloat16'))
    parser.add_argument('--retry-failed', action='store_true',
                        help='Permit exactly one new bounded attempt after inspecting failed evidence.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_generator_pilot import run_pilot

    run_pilot(root, args.model, device=args.device, retry_failed=args.retry_failed,
              overrides={key: getattr(args, key) for key in (
                  'batch_size', 'train_subset_size', 'warmup_steps', 'measured_steps',
                  'forward_repeats', 'seed', 'precision')})


if __name__ == '__main__':
    main()
