"""One copy of every outer TRAIN row plus every row of one production bank."""
import numpy as np

from .c_predictor_utility_data import UtilityDataset, _require
from .c_ratio_data import _checked_metadata

PREDICTORS = ('pyramidal_cnn', 'sf_raw', 'tcnet_no_tcn', 'population_readout')
GENERATORS = ('g6_epoch030', 'g8_memory_epoch032',
              'zuna_targeted_additional_epoch002')
COUNT = 13793
TOTAL = 2 * COUNT


def arm_specs():
    return [dict(id=f'real_plus_{g}', family='real_plus', generator=g,
                 real_count=COUNT, synthetic_count=COUNT, total_count=TOTAL) for g in GENERATORS]


def jobs_in_order():
    return [dict(predictor=p, arm=a['id']) for a in arm_specs() for p in PREDICTORS]


class FullAugmentationDataset(UtilityDataset):
    def __init__(self, real_train, banks, conditions, arm, real_metadata):
        specs = {a['id']: a for a in arm_specs()}
        _require(arm in specs, 'Unknown full-augmentation arm')
        _require(real_train.split == 'train' and len(real_train) == COUNT,
                 'Expected original outer TRAIN, never validation or TEST')
        _require(tuple(real_train.channel_names) == self.channel_names, 'Channel order differs')
        real, synthetic = _checked_metadata(real_metadata, conditions)
        _require(np.array_equal(real['source_index'], real_train.indices)
                 and real['subject_id'].tolist() == list(real_train.subject_ids), 'Real TRAIN order differs')
        self.arm, self.spec = arm, specs[arm]
        self._real_train, self._count = real_train, COUNT
        self._generator = self.spec['generator']
        bank = banks[self._generator]
        _require(bank.shape == (COUNT, 128, 500) and bank.dtype == np.float32
                 and not bank.flags.writeable, 'Expected full read-only float32 production bank')
        _require(synthetic['xy_pixels'].shape == (COUNT, 2), 'Expected 13793 continuous gaze labels')
        self._banks = {self._generator: bank}
        self._xy = np.array(synthetic['xy_pixels'], dtype=np.float32, copy=True)
        self._xy.flags.writeable = False
        self.subject_ids = tuple(real_train.subject_ids) + tuple(str(x) for x in synthetic['subject_id'])
        self.subjects = tuple(sorted(set(self.subject_ids)))
        _require(len(self.subject_ids) == TOTAL, 'Subject metadata count differs')

    def source_selection(self, index):
        position = self._position(index)
        if position < COUNT:
            return dict(kind='real', row=position)
        return dict(kind='synthetic', generator=self._generator, row=position-COUNT)

    def target_xy(self, index, *, dtype=np.float32):
        source = self.source_selection(index)
        xy = self._real_train.target_xy(source['row']) if source['kind'] == 'real' else self._xy[source['row']]
        return np.array(xy, dtype=dtype, copy=True)
