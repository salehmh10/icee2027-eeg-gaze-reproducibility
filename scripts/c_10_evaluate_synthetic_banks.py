"""Evaluate all four completed C banks on CPU; no generation or training."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manual-run', action='store_true')
    mode.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--samples-per-model', type=int, choices=(9656, 13793), default=13793)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_synthetic_bank_evaluation import preflight, run
    if args.preflight_only:
        contract = preflight(root, args.samples_per_model)
        print(json.dumps(dict(status='passed', banks=[b['candidate'] for b in contract['banks']],
            synthetic_samples=4*args.samples_per_model, full_real_reference_samples=9656,
            validation_panel_per_bank=500, training_steps=0, generated_samples=0,
            signal_arrays_decoded=0, device='cpu'), indent=2))
    else:
        run(root, args.samples_per_model)


if __name__ == '__main__':
    main()
