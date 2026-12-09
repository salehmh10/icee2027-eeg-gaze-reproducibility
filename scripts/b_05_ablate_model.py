"""Manually run one registered ablation and one independent screening seed."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from eeg_gaze.part_b_training import main


if __name__ == '__main__':
    main(allowed_experiments=['ocular_raw', 'residual_raw', 'concat_raw', 'gain_gaussian_raw'],
         default_profile='screen')
