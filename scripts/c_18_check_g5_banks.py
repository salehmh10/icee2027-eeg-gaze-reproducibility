"""CPU-only integrity and signal-quality checks of three completed G5 banks."""
from pathlib import Path
import sys

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from eeg_gaze.c_g5_bank_checks import run
    run(root)
