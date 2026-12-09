"""All outer TRAIN rows and all rows of each of three immutable banks, once."""
import numpy as np

from .c_full_augmentation_data import COUNT, GENERATORS, PREDICTORS, FullAugmentationDataset
from .c_predictor_utility_data import _require

TOTAL = 4 * COUNT
ARM = 'real_plus_g6_g8v2_zuna_all'


def arm_specs():
    return [dict(id=ARM, family='real_plus_multibank', generator='g6_g8v2_zuna_all',
        generators=list(GENERATORS), real_count=COUNT, synthetic_count=3*COUNT,
        per_bank_count=COUNT, total_count=TOTAL)]


def jobs_in_order():
    return [dict(predictor=p,arm=ARM) for p in PREDICTORS]


class MultibankAugmentationDataset(FullAugmentationDataset):
    def __init__(self,real_train,banks,conditions,arm,real_metadata):
        _require(arm==ARM and set(banks)==set(GENERATORS), 'Expected all three selected banks')
        # Reuse the frozen TRAIN identity, gaze, channel, shape and label checks.
        super().__init__(real_train,banks,conditions,'real_plus_'+GENERATORS[0],real_metadata)
        for g in GENERATORS:
            bank=banks[g]
            _require(bank.shape==(COUNT,128,500) and bank.dtype==np.float32 and not bank.flags.writeable,
                     'Expected complete read-only float32 bank: '+g)
        self.arm,self.spec=arm,arm_specs()[0]
        self._banks=dict(banks)
        self.subject_ids=tuple(real_train.subject_ids)+tuple(str(s) for s in conditions['subject_id'])*3
        self.subjects=tuple(sorted(set(self.subject_ids)))
        _require(len(self.subject_ids)==TOTAL, 'Four-source subject count differs')

    def source_selection(self,index):
        position=self._position(index)
        if position<COUNT: return dict(kind='real',row=position)
        block,row=divmod(position-COUNT,COUNT)
        return dict(kind='synthetic',generator=GENERATORS[block],row=row)
