"""Versioned final-test authorization; preserves all earlier frozen evidence."""
from __future__ import annotations

import hashlib

from .research_ensemble_common import (
    ROOT, require, now, read_json, digest, canonical_hash, write_json,
    freeze_json, project_path, SOURCES as PRIOR_SOURCES,
)

CONFIG = ROOT / 'configs/research_final_test_v2.json'
OUTPUT = ROOT / 'artifacts/research_final_test_v2'
PRIOR = ROOT / 'artifacts/research_ensemble_closure_v1'
PROTOCOL_ID = 'ab_final_test_v2_20261029'
ENSEMBLE_IDS = ('e01_N', 'e02_T', 'e03_S', 'e04_P', 'e05_NT', 'e12_NTP')
SOURCES = (*PRIOR_SOURCES,
    'configs/research_final_test_v2.json',
    'scripts/ab_09_final_test_v2.py',
    'src/eeg_gaze/research_final_common.py',
    'src/eeg_gaze/research_final_data.py',
    'src/eeg_gaze/research_final_metrics.py',
    'src/eeg_gaze/research_final_workflow.py',
    'tests/test_research_final_data.py',
    'tests/test_research_final_metrics.py',
    'tests/test_research_final_workflow.py',
)


def source_hashes():
    return {relative: digest(ROOT / relative) for relative in SOURCES}


def verify_sources(prepared):
    require(prepared['source_sha256'] == source_hashes(),
            'Final evaluation source/config changed after freeze')
    for relative, expected in prepared['prior_evidence_sha256'].items():
        require(digest(project_path(relative)) == expected,
                'Prior validation evidence changed: ' + relative)


def snapshot(prepared):
    for relative, expected in prepared['source_sha256'].items():
        payload = (ROOT / relative).read_bytes()
        require(hashlib.sha256(payload).hexdigest() == expected, 'Source changed during snapshot')
        target = OUTPUT / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            require(target.read_bytes() == payload, 'Immutable snapshot differs')
        else:
            target.write_bytes(payload)


def report_roster(prepared):
    """Stable reporting order chosen before opening test, never a test ranking."""
    a = ('naive_guessing', 'knn', 'rbf_svr', 'linear_regression', 'ridge',
         'lasso', 'elastic_net', 'random_forest', 'gradient_boost', 'adaboost',
         'xgboost', 'cnn', 'pyramidal_cnn', 'eegnet', 'inception_time', 'xception')
    later = ('tcnet_no_tcn', 'tcnet_pretrained', 'sf_raw', 'sf_rms250',
             'population_readout', 'concat_control')
    names = {member['experiment'] for member in prepared['members']}
    require(names == set(a[1:] + later), 'Final model-family roster differs')
    require(prepared['config']['test_ensemble_ids'] == list(ENSEMBLE_IDS),
            'Final ensemble roster differs')
    return [*a, *later, *ENSEMBLE_IDS]
