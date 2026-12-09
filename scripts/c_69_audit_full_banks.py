"""Check or explicitly run the complete G8/Zuna signal-bank audit on CPU."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'run'))
    parser.add_argument('--include-full-estimator-train', action='store_true',
        help='Also read all 13793 outer-TRAIN rows, including 2086 generator-inner-TEST rows; separate output.')
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT/'src'))
    from eeg_gaze import c_full_bank_signal_audit as audit
    from c_14_train_ratios_compatible import subject_metadata_compatibility
    with subject_metadata_compatibility():
        method = audit.check if args.command == 'check' else audit.run
        result = method(ROOT, include_full_estimator_train=args.include_full_estimator_train)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
