"""Route 4, part 2: baseline.

Use --all for this stage, or --experiment NAME --seed N for one run. --all includes train-only signal-summary diagnostics; --diagnostics runs only those controls.
Prepared by text editing only; no runtime validation has been performed.
Example (run only after the user requests it):
  .venv\\Scripts\\python.exe scripts\\r4_02_baseline.py --manual-run --all
No action runs on import. No download or final-test stage is provided.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    from eeg_gaze.research_routes_workflow import main
    main("route4", 2)

