"""G5 arms reuse exact historical TRAIN subsets and measured gaze labels."""
import numpy as np

from .c_predictor_utility_data import UtilityDataset, _strata, _validate_selection, _require
from .c_ratio_data import _validate_integrity, _checked_metadata

BANKS = ('g5_response74', 'g5_base82', 'g5_base40')
PREDICTORS = ('pyramidal_cnn', 'sf_raw', 'tcnet_no_tcn', 'population_readout')
COUNT = 13793
RATIO_FAMILIES = ('mixed_r10', 'mixed_r20', 'mixed_r30')


def arm_specs(pool='new'):
    _require(pool in ('new', 'all', 'none'), 'Unknown pooled-bank scope')
    rows = []
    for bank in BANKS:
        rows.extend([
            dict(id=f'synthetic_{bank}', family='synthetic', generator=bank, real_count=0, synthetic_count=COUNT),
            dict(id=f'real_plus_{bank}', family='real_plus', generator=bank, real_count=COUNT, synthetic_count=COUNT),
            dict(id=f'real_plus_half_{bank}', family='real_plus_half', generator=bank,
                 real_count=COUNT, synthetic_count=COUNT // 2),
        ])
        for percentage, nreal in ((10, 1379), (20, 2759), (30, 4138)):
            rows.append(dict(id=f'mixed_r{percentage}_{bank}', family=f'mixed_r{percentage}',
                generator=bank, real_count=nreal, synthetic_count=COUNT-nreal))
    if pool != 'none':
        for prefix, nreal in (('synthetic', 0), ('real_plus', COUNT)):
            rows.append(dict(id=f'{prefix}_pool_{pool}', family=f'{prefix}_pool', generator='pool',
                             real_count=nreal, synthetic_count=COUNT))
    return [dict(row, total_count=row['real_count'] + row['synthetic_count']) for row in rows]


def ratio_arm_specs():
    """Only the nine authorized per-bank ratio arms; no other fresh training."""
    return [row for row in arm_specs('none') if row['family'] in RATIO_FAMILIES]


def pooled_selection(conditions, scope, seed=20261129):
    _require(scope in ('new', 'all', 'none'), 'Unknown pooled-bank scope')
    names = (() if scope == 'none' else BANKS if scope == 'new' else ('g1', 'g2', 'g3', 'g4', *BANKS))
    count, keys, groups = _strata(conditions)
    if not names:
        return dict(scope=scope, generators=[], assignment=[], strata=[])
    rng = np.random.default_rng(seed)
    cycle = rng.permutation(len(names))
    assignment = np.empty(count, dtype=np.int64)
    carried, strata = 0, []
    for key, group in zip(keys, groups):
        shuffled = rng.permutation(group)
        assignment[shuffled] = cycle[(np.arange(len(group)) + carried) % len(names)]
        carried += len(group)
        totals = np.bincount(assignment[group], minlength=len(names))
        _require(int(totals.max()-totals.min()) <= 1, 'Unbalanced pooled stratum')
        strata.append(dict(subject_index=key[0], stimulus_index=key[1], counts=totals.tolist()))
    totals = np.bincount(assignment, minlength=len(names))
    _require(int(totals.max()-totals.min()) <= 1, 'Unbalanced pooled bank')
    return dict(scope=scope, seed=seed, generators=list(names), assignment=assignment.tolist(),
                counts=totals.tolist(), strata=strata)


class G5Dataset(UtilityDataset):
    """Read-only lazy mixed view; original units and labels, no second normalization."""
    def __init__(self, real_train, banks, conditions, arm, selection, real_metadata):
        count, _, groups = _strata(conditions)
        _require(count == COUNT and len(real_train) == count and real_train.split == 'train',
                 'Expected original outer TRAIN and full 13793-row banks')
        _require(tuple(real_train.channel_names) == self.channel_names, 'Real channel order differs')
        half, _ = _validate_selection(count, selection['half'], groups)
        _validate_integrity(selection['ratios'])
        real, synthetic = _checked_metadata(real_metadata, conditions)
        _require(np.array_equal(real['source_index'], real_train.indices)
                 and real['subject_id'].tolist() == list(real_train.subject_ids), 'Real TRAIN order differs')
        pool = selection['pool']
        _require(pool == pooled_selection(conditions, pool['scope']), 'Pooled selection changed')
        specs = {row['id']: row for row in arm_specs(pool['scope'])}
        _require(arm in specs, 'Unknown G5 arm')
        self.arm, self.spec = arm, specs[arm]
        self._real_train, self._count = real_train, count
        family = self.spec['family']
        if family.startswith('mixed_r'):
            fraction = selection['ratios']['fractions'][family.removeprefix('mixed_')]
            real_rows, fake_rows = fraction['real_rows'], fraction['synthetic_rows']
        else:
            real_rows = range(count) if self.spec['real_count'] else []
            fake_rows = half if family == 'real_plus_half' else range(count)
        self._real_rows = np.asarray(list(real_rows), dtype=np.int64)
        self._synthetic_rows = np.asarray(list(fake_rows), dtype=np.int64)
        _require(len(self._real_rows) == self.spec['real_count']
                 and len(self._synthetic_rows) == self.spec['synthetic_count'], 'Arm counts differ')
        self._generator = self.spec['generator']
        self._pool_names = tuple(pool['generators'])
        self._pool = np.asarray(pool['assignment'], dtype=np.int64)
        self._xy = np.array(synthetic['xy_pixels'], dtype=np.float32, copy=True)
        needed = self._pool_names if self._generator == 'pool' else (self._generator,)
        self._banks = {}
        for name in needed:
            value = banks[name]
            _require(value.shape == (count, 128, 500) and value.dtype == np.float32
                     and not value.flags.writeable, 'Bank must be a read-only original-unit float32 array')
            self._banks[name] = value
        self.subject_ids = tuple(str(s) for s in real['subject_id'][self._real_rows]) + tuple(
            str(s) for s in synthetic['subject_id'][self._synthetic_rows])
        self.subjects = tuple(sorted(set(self.subject_ids)))
        for value in (self._xy, self._real_rows, self._synthetic_rows, self._pool):
            value.flags.writeable = False

    def source_selection(self, index):
        position = self._position(index)
        if position < self.spec['real_count']:
            return dict(kind='real', row=int(self._real_rows[position]))
        row = int(self._synthetic_rows[position - self.spec['real_count']])
        bank = self._pool_names[int(self._pool[row])] if self._generator == 'pool' else self._generator
        return dict(kind='synthetic', generator=bank, row=row)

    def target_xy(self, index, *, dtype=np.float32):
        source = self.source_selection(index)
        xy = self._real_train.target_xy(source['row']) if source['kind'] == 'real' else self._xy[source['row']]
        return np.array(xy, dtype=dtype, copy=True)
