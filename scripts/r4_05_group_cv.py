"""Route 4, part 5: group cv.

Use --select to freeze candidates, then --all for 3 folds x 2 seeds.
Prepared by text editing only; no runtime validation has been performed.
Example (run only after the user requests it):
  .venv\\Scripts\\python.exe scripts\\r4_05_group_cv.py --manual-run --select
No action runs on import. No download or final-test stage is provided.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    from eeg_gaze.research_routes_workflow import main
    main("route4", 5)

