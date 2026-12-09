"""Manually run one independent screening seed of the matched Part B baseline."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from eeg_gaze.part_b_training import main


if __name__ == '__main__':
    main(allowed_experiments=['sf_raw'], default_profile='screen')
