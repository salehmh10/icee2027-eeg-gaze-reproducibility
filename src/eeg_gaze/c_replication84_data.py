"""The user's 84 jobs and lazy, historically matched TRAIN views."""
from __future__ import annotations

import numpy as np
from .c_predictor_utility_data import UtilityDataset, _require

PREDICTORS = ('pyramidal_cnn', 'sf_raw', 'tcnet_no_tcn', 'population_readout')
GENERATOR = 'g8_memory_epoch032'
COUNT = 13793
REAL_COUNTS = {10: 1379, 20: 2759, 30: 4138, 50: 6897}


def jobs_in_order():
    jobs = []
    def add(number, predictor, seed, arm, stage, **extra):
        jobs.append(dict(user_id=number, predictor=predictor, seed=seed,
                         arm=arm, stage=stage, **extra))
    for i, p in enumerate(PREDICTORS):
        add(73+i, p, 11, 'real_head5_to_real', 'head_real')
    for si, seed in enumerate((22, 33)):
        for i, p in enumerate(PREDICTORS):
            add(33+si*4+i, p, seed, 'synthetic_'+GENERATOR, 'fresh')
    for si, seed in enumerate((22, 33)):
        for i, p in enumerate(PREDICTORS):
            add(65+si*4+i, p, seed, GENERATOR+'_head5_to_real', 'head_g8',
                dependency_id=33+si*4+i)
    for si, seed in enumerate((22, 33)):
        for i, p in enumerate(PREDICTORS):
            add(77+si*4+i, p, seed, 'real_head5_to_real', 'head_real',
                dependency_id=65+si*4+i)
    for ri, ratio in enumerate((10, 20, 30)):
        for si, seed in enumerate((22, 33)):
            for i, p in enumerate(PREDICTORS):
                add(1+si*16+ri*4+i, p, seed, f'real_only_r{ratio}', 'fresh')
            for i, p in enumerate(PREDICTORS):
                add(41+si*12+ri*4+i, p, seed, f'mixed_r{ratio}_{GENERATOR}', 'fresh')
    for si, seed in enumerate((22, 33)):
        for i, p in enumerate(PREDICTORS):
            add(13+si*16+i, p, seed, 'real_only_r50', 'fresh')
    assert len(jobs) == 84 and {j['user_id'] for j in jobs} == set(range(1, 85))
    return jobs


def counts(arm):
    if arm.startswith('real_only_r'):
        return REAL_COUNTS[int(arm.removeprefix('real_only_r'))], 0
    if arm == 'synthetic_'+GENERATOR:
        return 0, COUNT
    if arm.startswith('mixed_r') and arm.endswith('_'+GENERATOR):
        n = REAL_COUNTS[int(arm.split('_')[1][1:])]
        return n, COUNT-n
    if arm in ('real_head5_to_real', GENERATOR+'_head5_to_real'):
        return COUNT, 0
    raise ValueError('Unregistered training arm: '+arm)


class ReplicationDataset(UtilityDataset):
    """Same stored row identities for both seeds and each real/mixed pair."""
    def __init__(self, real_train, bank, conditions, arm, selections):
        _require(real_train.split == 'train' and len(real_train) == COUNT,
                 'Expected original outer TRAIN only')
        _require(tuple(real_train.channel_names) == self.channel_names, 'Channel order changed')
        nr, ns = counts(arm)
        self.arm, self.spec = arm, dict(real_count=nr, synthetic_count=ns, total_count=nr+ns)
        self._real_train = real_train
        if arm.startswith(('real_only_r', 'mixed_r')):
            key = 'r'+str(int(arm.removeprefix('real_only_r')) if arm.startswith('real_only')
                         else int(arm.split('_')[1][1:]))
            real_rows = selections[key]['real_rows']
            synthetic_rows = selections[key]['synthetic_rows'] if ns else []
        else:
            real_rows, synthetic_rows = (range(COUNT) if nr else []), (range(COUNT) if ns else [])
        self._real_rows = np.asarray(list(real_rows), dtype=np.int64)
        self._synthetic_rows = np.asarray(list(synthetic_rows), dtype=np.int64)
        for rows, size in ((self._real_rows, nr), (self._synthetic_rows, ns)):
            _require(len(rows) == size and len(set(rows.tolist())) == size
                     and np.all((rows >= 0) & (rows < COUNT)), 'Invalid or duplicate row selection')
            rows.flags.writeable = False
        self._banks = {}
        if ns:
            _require(bank.shape == (COUNT,128,500) and bank.dtype == np.float32
                     and not bank.flags.writeable, 'Expected immutable original-unit G8 bank')
            self._banks[GENERATOR] = bank
        self._xy = np.array(conditions['xy_pixels'], dtype=np.float32, copy=True)
        _require(self._xy.shape == (COUNT,2) and np.isfinite(self._xy).all(), 'Invalid gaze conditions')
        self._xy.flags.writeable = False
        subjects = np.asarray(conditions['subject_id']).astype(str)
        _require(set(subjects) <= set(real_train.subject_ids), 'Non-TRAIN synthetic subject')
        self.subject_ids = tuple(real_train.subject_ids[i] for i in self._real_rows) + tuple(
            str(subjects[i]) for i in self._synthetic_rows)
        self.subjects = tuple(sorted(set(self.subject_ids)))

    def source_selection(self, index):
        i = self._position(index)
        if i < self.spec['real_count']:
            return dict(kind='real', row=int(self._real_rows[i]))
        return dict(kind='synthetic', generator=GENERATOR,
                    row=int(self._synthetic_rows[i-self.spec['real_count']]))

    def target_xy(self, index, *, dtype=np.float32):
        s = self.source_selection(index)
        xy = self._real_train.target_xy(s['row']) if s['kind'] == 'real' else self._xy[s['row']]
        return np.array(xy, dtype=dtype, copy=True)
