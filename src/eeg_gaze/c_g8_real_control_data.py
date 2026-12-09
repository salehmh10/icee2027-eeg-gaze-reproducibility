"""Matched real-only controls for the frozen G8-memory 40/50 mixtures."""
import numpy as np

from .c_g8_extended_ratio_data import (
    COUNT, PREDICTORS, validate_extended_selections,
)
from .c_predictor_utility_data import UtilityDataset, _require
from .c_ratio_data import _checked_metadata


def arm_specs():
    return [dict(id=f'real_only_r{p}', family=f'real_only_r{p}',
                 generator=None, real_count=n, synthetic_count=0, total_count=n)
            for p, n in ((40, 5517), (50, 6897))]


def jobs_in_order():
    return [dict(predictor=p, arm=a['id']) for a in arm_specs() for p in PREDICTORS]


class G8MatchedRealDataset(UtilityDataset):
    """Use exactly the real rows from the corresponding mixture, once each."""
    def __init__(self, real_train, conditions, arm, selection,
                 real_metadata, historical_selection):
        _require(real_train.split == 'train' and len(real_train) == COUNT,
                 'Expected original outer TRAIN only')
        _require(tuple(real_train.channel_names) == self.channel_names,
                 'Real channel order differs')
        validate_extended_selections(real_metadata, conditions, selection, historical_selection)
        real, _ = _checked_metadata(real_metadata, conditions)
        _require(np.array_equal(real['source_index'], real_train.indices)
                 and real['subject_id'].tolist() == list(real_train.subject_ids),
                 'Real TRAIN order differs')
        specs = {a['id']: a for a in arm_specs()}
        _require(arm in specs, 'Only real-only 40/50 controls are authorized')
        self.arm, self.spec = arm, specs[arm]
        self._real_train = real_train
        fraction = selection['fractions'][arm.removeprefix('real_only_')]
        self._real_rows = np.array(fraction['real_rows'], dtype=np.int64, copy=True)
        _require(len(self._real_rows) == self.spec['real_count']
                 and len(set(self._real_rows)) == len(self._real_rows),
                 'Real control count or uniqueness differs')
        self._real_rows.flags.writeable = False
        self.subject_ids = tuple(str(s) for s in real['subject_id'][self._real_rows])
        self.subjects = tuple(sorted(set(self.subject_ids)))

    def source_selection(self, index):
        return dict(kind='real', row=int(self._real_rows[self._position(index)]))

    def target_xy(self, index, *, dtype=np.float32):
        return np.array(self._real_train.target_xy(self.source_selection(index)['row']),
                        dtype=dtype, copy=True)
