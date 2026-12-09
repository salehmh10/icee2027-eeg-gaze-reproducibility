"""Part A0.05: freeze a clean alternative split; no training is performed."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from eeg_gaze.data.clean_split import main

if __name__ == '__main__':
    main()
