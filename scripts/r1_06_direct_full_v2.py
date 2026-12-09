"""Manual direct-full training of the two observed top screen models.

Five seeds per model, fixed 300-second cooling, independent initialization,
same-run resume and no CV prerequisite. Original Route1 files stay unchanged.
No training, download or data access occurs on import.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

if __name__ == '__main__':
    from eeg_gaze.research_route1_direct_full_workflow import main_train
    main_train()
