"""Extend frozen G8 10/20/30 selections to 40/50 without changing old rows."""
from copy import deepcopy

import numpy as np

from .c_g8_ratio_data import COUNT, GENERATOR, PREDICTORS, G8RatioDataset
from .c_predictor_utility_data import _require, _strata
from .c_ratio_data import (
    _audit, _checked_metadata, _digest, _nested_rows, _validate_integrity,
    validate_selections,
)

PERCENTAGES = (40, 50)


def arm_specs():
    return [dict(id=f'mixed_r{p}_{GENERATOR}', family=f'mixed_r{p}',
                 generator=GENERATOR, real_count=n, synthetic_count=COUNT-n,
                 total_count=COUNT)
            for p, n in ((40, 5517), (50, 6897))]


def jobs_in_order():
    return [dict(predictor=p, arm=a['id']) for a in arm_specs() for p in PREDICTORS]


def extend_selections(real_metadata, conditions, historical):
    """Real prefixes continue; synthetic prefixes shrink inside frozen r30.

    Adding smaller synthetic targets to the original algorithm would change
    its old tie-breaking stream. Instead, stratified nested selections are
    drawn inside the unchanged historical r30 synthetic subset. Both sources
    retain subject/nominal-cell stratification and measured continuous labels.
    """
    validate_selections(real_metadata, conditions, historical)
    real, synthetic = _checked_metadata(real_metadata, conditions)
    count, seed = len(real['source_index']), historical['seed']
    _require(count == COUNT, 'Expected the original 13793-row TRAIN/bank universe')
    counts = {p: (count*p+50)//100 for p in (10, 20, 30, 40, 50)}
    real_choices = _nested_rows(real, list(counts.values()), seed)
    for p in (10, 20, 30):
        _require(real_choices[counts[p]] == historical['fractions'][f'r{p}']['real_rows'],
                 'Historical real selection changed while extending prefixes')
    parent_rows = np.asarray(historical['fractions']['r30']['synthetic_rows'], dtype=np.int64)
    subset = {k: v[parent_rows] for k, v in synthetic.items()}
    subchoices = _nested_rows(subset, [count-counts[p] for p in PERCENTAGES], seed+1)
    result = deepcopy(historical)
    for p in PERCENTAGES:
        real_rows = real_choices[counts[p]]
        synthetic_rows = sorted(parent_rows[subchoices[count-counts[p]]].tolist())
        result['fractions'][f'r{p}'] = dict(real_percent=p, real_count=counts[p],
            synthetic_count=count-counts[p], real_rows=real_rows, synthetic_rows=synthetic_rows,
            real_audit=_audit(real, real_rows), synthetic_audit=_audit(synthetic, synthetic_rows))
    result.update(algorithm='extend_real_prefix_and_subselect_frozen_r30_synthetic_v1',
        parent_selection_sha256=historical['selection_sha256'],
        nesting=dict(real='r10_subset_r20_subset_r30_subset_r40_subset_r50',
                     synthetic='r50_subset_r40_subset_r30_subset_r20_subset_r10'))
    result.pop('selection_sha256')
    result['selection_sha256'] = _digest(result)
    return result


def validate_extended_selections(real_metadata, conditions, selection, historical):
    _validate_integrity(selection)
    _require(selection == extend_selections(real_metadata, conditions, historical),
             'Extended selection differs from frozen metadata or nested algorithm')


class G8ExtendedRatioDataset(G8RatioDataset):
    """Same lazy original-unit view; only the two newly authorized arms."""

    def __init__(self, real_train, banks, conditions, arm, selection,
                 real_metadata, historical_selection):
        count, _, _ = _strata(conditions)
        _require(count == COUNT and len(real_train) == count and real_train.split == 'train',
                 'Expected original outer TRAIN and full G8 bank')
        _require(tuple(real_train.channel_names) == self.channel_names, 'Real channel order differs')
        validate_extended_selections(real_metadata, conditions, selection, historical_selection)
        real, synthetic = _checked_metadata(real_metadata, conditions)
        _require(np.array_equal(real['source_index'], real_train.indices)
                 and real['subject_id'].tolist() == list(real_train.subject_ids), 'Real TRAIN order differs')
        specs = {a['id']: a for a in arm_specs()}
        _require(arm in specs, 'Unknown extended G8 ratio arm')
        self.arm, self.spec = arm, specs[arm]
        self._real_train, self._count = real_train, count
        fraction = selection['fractions'][self.spec['family'].removeprefix('mixed_')]
        self._real_rows = np.asarray(fraction['real_rows'], dtype=np.int64)
        self._synthetic_rows = np.asarray(fraction['synthetic_rows'], dtype=np.int64)
        _require(len(self._real_rows) == self.spec['real_count']
                 and len(self._synthetic_rows) == self.spec['synthetic_count'], 'Extended arm counts differ')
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
