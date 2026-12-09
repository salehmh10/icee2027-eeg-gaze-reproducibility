"""Four G8 memory synthetic-only jobs: original EEG units and pixel targets."""

import numpy as np

from .c_predictor_utility_data import UtilityDataset, _require, _strata
from .c_ratio_data import _validate_integrity, _checked_metadata


PREDICTORS = ('pyramidal_cnn', 'sf_raw', 'tcnet_no_tcn', 'population_readout')
GENERATOR = 'g8_memory_epoch032'
COUNT = 13793


def arm_specs():
    """Only the full synthetic bank is authorized for this version."""
    return [dict(id=f'synthetic_{GENERATOR}', family='synthetic', generator=GENERATOR,
                 real_count=0, synthetic_count=COUNT, total_count=COUNT)]


def jobs_in_order():
    return [dict(predictor=p, arm=a['id']) for a in arm_specs() for p in PREDICTORS]


class G8Dataset(UtilityDataset):
    """Read-only bank view; real TRAIN is checked through metadata only."""

    def __init__(self, real_train, banks, conditions, arm, selection, real_metadata):
        count, _, _ = _strata(conditions)
        _require(count == COUNT and len(real_train) == count and real_train.split == 'train',
                 'Expected original outer TRAIN and full G8 memory bank')
        _require(tuple(real_train.channel_names) == self.channel_names, 'Real channel order differs')
        _validate_integrity(selection)
        real, synthetic = _checked_metadata(real_metadata, conditions)
        _require(np.array_equal(real['source_index'], real_train.indices)
                 and real['subject_id'].tolist() == list(real_train.subject_ids), 'Real TRAIN order differs')
        specs = {a['id']: a for a in arm_specs()}
        _require(arm in specs, 'Unknown G8 training arm')
        self.arm, self.spec = arm, specs[arm]
        self._real_train, self._count = real_train, count
        self._real_rows = np.asarray([], dtype=np.int64)
        self._synthetic_rows = np.arange(count, dtype=np.int64)
        _require(len(self._real_rows) == self.spec['real_count']
                 and len(self._synthetic_rows) == self.spec['synthetic_count'], 'G8 arm counts differ')
        bank = banks[GENERATOR]
        _require(bank.shape == (count, 128, 500) and bank.dtype == np.float32
                 and not bank.flags.writeable, 'Expected read-only original-unit float32 bank')
        self._banks = {GENERATOR: bank}
        self._xy = np.array(synthetic['xy_pixels'], dtype=np.float32, copy=True)
        self.subject_ids = tuple(str(s) for s in synthetic['subject_id'][self._synthetic_rows])
        self.subjects = tuple(sorted(set(self.subject_ids)))
        _require(len(self.subject_ids) == len(self), 'Subject metadata count differs')
        for a in (self._real_rows, self._synthetic_rows, self._xy):
            a.flags.writeable = False

    def source_selection(self, index):
        position = self._position(index)
        return dict(kind='synthetic', generator=GENERATOR,
                    row=int(self._synthetic_rows[position]))

    def target_xy(self, index, *, dtype=np.float32):
        source = self.source_selection(index)
        return np.array(self._xy[source['row']], dtype=dtype, copy=True)
