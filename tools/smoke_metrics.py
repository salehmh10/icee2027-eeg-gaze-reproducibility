"""Synthetic-coordinate smoke check; no EEG, checkpoints or model inference."""
from pathlib import Path
import importlib.util, json, math, sys
sys.dont_write_bytecode=True
path=Path(__file__).resolve().parents[1]/'src/eeg_gaze/regression_metrics.py'
spec=importlib.util.spec_from_file_location('packaged_regression_metrics',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
m=module.regression_metrics([[3,4],[0,0]],[[0,0],[0,0]],subject_ids=['artificial_a','artificial_b'])
assert math.isclose(m['coordinate_rmse_px'],2.5)
assert math.isclose(m['coordinate_rmse_mm'],1.25)
assert math.isclose(m['radial_rmse_px'],math.sqrt(12.5))
assert math.isclose(m['mean_euclidean_px'],2.5)
assert m['sample_count']==2 and m['subject_count']==2
try:module.regression_metrics([],[])
except ValueError:pass
else:raise AssertionError('Empty coordinates accepted')
print(json.dumps({'ok':True,'scope':'two artificial coordinates; no EEG, model or test access',
    'checks':['coordinate versus radial RMSE','pixels-to-mm conversion','grouping','empty-input rejection']}))
