"""Part A0-05b: independently verify source values and the frozen clean split."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from eeg_gaze.data.split_validation import main


if __name__ == '__main__':
    main()
