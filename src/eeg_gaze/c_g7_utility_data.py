"""Four G7 views: exact historical ratio rows, original EEG units, pixel targets."""
import numpy as np
from .c_predictor_utility_data import UtilityDataset, _require, _strata
from .c_ratio_data import _validate_integrity, _checked_metadata

PREDICTORS = ('pyramidal_cnn', 'sf_raw', 'tcnet_no_tcn', 'population_readout')
GENERATOR = 'g7_epoch099'
COUNT = 13793


def arm_specs():
    rows = [dict(id=f'synthetic_{GENERATOR}', family='synthetic', generator=GENERATOR,
                 real_count=0, synthetic_count=COUNT, total_count=COUNT)]
    for percentage, count in ((10, 1379), (20, 2759), (30, 4138)):
        rows.append(dict(id=f'mixed_r{percentage}_{GENERATOR}', family=f'mixed_r{percentage}',
                         generator=GENERATOR, real_count=count, synthetic_count=COUNT-count, total_count=COUNT))
    return rows


def jobs_in_order():
    # All four pure-synthetic jobs precede every mixed-data job.
    return [dict(predictor=p, arm=a['id']) for a in arm_specs() for p in PREDICTORS]


class G7Dataset(UtilityDataset):
    def __init__(self, real_train, banks, conditions, arm, selection, real_metadata):
        count, _, _ = _strata(conditions)
        _require(count == COUNT and len(real_train) == count and real_train.split == 'train',
                 'Expected original outer TRAIN and full G7 bank')
        _require(tuple(real_train.channel_names) == self.channel_names, 'Real channel order differs')
        _validate_integrity(selection)
        real, synthetic = _checked_metadata(real_metadata, conditions)
        _require(np.array_equal(real['source_index'], real_train.indices)
                 and real['subject_id'].tolist() == list(real_train.subject_ids), 'Real TRAIN order differs')
        specs = {a['id']: a for a in arm_specs()}
        _require(arm in specs, 'Unknown G7 training arm')
        self.arm, self.spec = arm, specs[arm]
        self._real_train, self._count = real_train, count
        if self.spec['family'] == 'synthetic':
            real_rows, synthetic_rows = [], range(count)
        else:
            fraction = selection['fractions'][self.spec['family'].removeprefix('mixed_')]
            real_rows, synthetic_rows = fraction['real_rows'], fraction['synthetic_rows']
        self._real_rows = np.asarray(list(real_rows), dtype=np.int64)
        self._synthetic_rows = np.asarray(list(synthetic_rows), dtype=np.int64)
        _require(len(self._real_rows) == self.spec['real_count']
                 and len(self._synthetic_rows) == self.spec['synthetic_count'], 'G7 arm counts differ')
        bank = banks[GENERATOR]
        _require(bank.shape == (count, 128, 500) and bank.dtype == np.float32
                 and not bank.flags.writeable, 'Expected read-only original-unit float32 bank')
        self._banks = {GENERATOR: bank}
        self._xy = np.array(synthetic['xy_pixels'], dtype=np.float32, copy=True)
        self.subject_ids = tuple(str(s) for s in real['subject_id'][self._real_rows]) + tuple(
            str(s) for s in synthetic['subject_id'][self._synthetic_rows])
        self.subjects = tuple(sorted(set(self.subject_ids)))
        _require(len(self.subject_ids) == len(self), 'Subject metadata count differs')
        for a in (self._real_rows, self._synthetic_rows, self._xy):
            a.flags.writeable = False

    def source_selection(self, index):
        position = self._position(index)
        if position < self.spec['real_count']:
            return dict(kind='real', row=int(self._real_rows[position]))
        return dict(kind='synthetic', generator=GENERATOR,
                    row=int(self._synthetic_rows[position-self.spec['real_count']]))

    def target_xy(self, index, *, dtype=np.float32):
        source = self.source_selection(index)
        xy = self._real_train.target_xy(source['row']) if source['kind'] == 'real' else self._xy[source['row']]
        return np.array(xy, dtype=dtype, copy=True)
