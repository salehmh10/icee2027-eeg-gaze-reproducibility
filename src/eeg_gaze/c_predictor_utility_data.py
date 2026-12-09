"""Metadata-only arm selection and lazy raw-EEG views for C utility training.

The four synthetic banks share the same condition rows. A pooled row selects
exactly one generator, and half-bank experiments use the same nested subset
for G3 and G4. Synthetic-only views never read a real EEG sample. Dataset
construction does not scan signal arrays or fit any preprocessing parameters.
"""
from __future__ import annotations

import operator

import numpy as np


GENERATORS = ('g1', 'g2', 'g3', 'g4')
SELECTION_SEED = 20261129


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name):
    _require(not isinstance(value, (bool, np.bool_)), f'{name} must be an integer')
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be an integer') from exc


def _indices(value, name, size):
    array = np.asarray(value)
    _require(array.ndim == 1 and len(array) == size, f'{name} length differs')
    # Empty lists have a NumPy floating dtype, but contain no invalid indices.
    _require(not size or array.dtype.kind in 'iu', f'{name} must contain integers')
    return np.array(array, dtype=np.int64, copy=True)


def _strata(conditions):
    subjects = np.asarray(conditions['subject_index'])
    _require(subjects.ndim == 1 and len(subjects) > 0, 'Empty or malformed conditions')
    count = len(subjects)
    subjects = _indices(subjects, 'subject_index', count)
    stimulus = _indices(conditions['stimulus_index'], 'stimulus_index', count)
    _require(np.all(subjects >= 0), 'Negative subject index')
    # Stimulus -1 is an explicit nominal-cell value in the existing metadata.
    keys = sorted(set(zip(subjects.tolist(), stimulus.tolist())))
    groups = [np.flatnonzero((subjects == subject) & (stimulus == cell))
              for subject, cell in keys]
    return count, keys, groups


def make_selections(conditions, seed=SELECTION_SEED):
    """Return JSON-compatible nested half-bank and balanced four-bank choices.

    Half-bank quotas use integer largest remainders, with seeded random tie
    breaks, over subject x nominal-stimulus strata. A shuffled cycle carried
    across strata makes pooled generator counts differ by at most one both
    globally and within every stratum. No signal arrays are read here.
    """
    seed = _integer(seed, 'seed')
    _require(seed >= 0, 'Seed must be nonnegative')
    count, keys, groups = _strata(conditions)
    target = count // 2
    rng = np.random.default_rng(seed)
    sizes = np.array([len(group) for group in groups], dtype=np.int64)
    numerators = sizes * target
    quotas = numerators // count
    remainders = numerators % count
    ties = rng.permutation(len(groups))
    ranked = ties[np.argsort(-remainders[ties], kind='stable')]
    quotas[ranked[:target - int(quotas.sum())]] += 1
    half_rows = sorted(int(row) for group, quota in zip(groups, quotas)
                       for row in rng.permutation(group)[:int(quota)])
    cycle = rng.permutation(4)
    pool = np.empty(count, dtype=np.int64)
    carried = 0
    for group in groups:
        shuffled = rng.permutation(group)
        pool[shuffled] = cycle[(np.arange(len(group)) + carried) % 4]
        carried += len(group)
    return dict(schema_version=1, seed=seed, bank_count=count, half_count=target,
                half_rows=half_rows, pool_generators=pool.tolist(),
                strata=[dict(subject_index=subject, stimulus_index=cell,
                             bank_count=len(group), half_count=int(quota),
                             pool_counts=np.bincount(pool[group], minlength=4).tolist())
                        for (subject, cell), group, quota in zip(keys, groups, quotas)])


def _validate_selection(count, selection, groups=None):
    _require(selection.get('schema_version') == 1
             and selection.get('bank_count') == count
             and selection.get('half_count') == count // 2,
             'Selection identity or counts differ')
    half = _indices(selection['half_rows'], 'half_rows', count // 2)
    pool = _indices(selection['pool_generators'], 'pool_generators', count)
    _require(np.all((half >= 0) & (half < count)) and len(np.unique(half)) == len(half),
             'Half-bank rows are repeated or out of range')
    _require(np.all((pool >= 0) & (pool < 4)), 'Pool generator index out of range')
    totals = np.bincount(pool, minlength=4)
    _require(int(totals.max() - totals.min()) <= 1, 'Pool is not globally balanced')
    if groups is not None:
        chosen = np.zeros(count, dtype=bool)
        chosen[half] = True
        target = count // 2
        sizes = np.asarray([len(group) for group in groups], dtype=np.int64)
        floors = sizes * target // count
        remainders = sizes * target % count
        observed = np.asarray([int(chosen[group].sum()) for group in groups])
        extras = observed - floors
        _require(np.all((extras == 0) | ((extras == 1) & (remainders > 0))),
                 'Half-bank stratum quota differs from largest remainders')
        if np.any(extras == 1) and np.any(extras == 0):
            _require(remainders[extras == 1].min() >= remainders[extras == 0].max(),
                     'Half-bank does not use the largest remainders')
        for group in groups:
            totals = np.bincount(pool[group], minlength=4)
            _require(int(totals.max() - totals.min()) <= 1,
                     'Pool is not balanced within a subject/stimulus stratum')
    return half, pool


def arm_specs(count, selection):
    """The 13 new training arms; the historical real-only arm is not repeated."""
    count = _integer(count, 'count')
    _require(count > 0, 'Count must be positive')
    half, _ = _validate_selection(count, selection)
    rows = [('real_duplicate', 2 * count, 0)]
    rows += [(f'synthetic_{model}', 0, count) for model in GENERATORS]
    rows += [(f'real_plus_{model}', count, count) for model in GENERATORS]
    rows += [('synthetic_pool', 0, count), ('real_plus_pool', count, count)]
    rows += [(f'real_plus_half_{model}', count, len(half)) for model in ('g3', 'g4')]
    return [dict(id=name, real_count=real, synthetic_count=synthetic,
                 total_count=real + synthetic) for name, real, synthetic in rows]


class UtilityDataset:
    """Lazy arm view yielding independent raw float32 EEG and pixel labels.

    Banks must be read-only arrays or memory maps shaped [N,128,500]. The
    caller owns and closes them. Real rows precede synthetic rows; a shuffled
    training loader handles their order. The real-duplication control repeats
    the same real rows virtually, without making another signal file.
    """
    split = 'train'
    channel_count = 128
    time_samples = 500
    sampling_rate_hz = 500
    channel_names = tuple(f'E{number}' for number in range(1, 129))
    omitted_channel = 'Cz'

    def __init__(self, real_train, banks, conditions, arm, selection):
        count, _, groups = _strata(conditions)
        half, pool = _validate_selection(count, selection, groups)
        specs = {row['id']: row for row in arm_specs(count, selection)}
        _require(isinstance(arm, str) and arm in specs, f'Unknown utility arm: {arm}')
        self.arm = arm
        self.spec = dict(specs[arm])
        self._count = count
        self._real_train = real_train
        _require(len(real_train) == count, 'Real training and bank counts differ')
        _require(getattr(real_train, 'split', None) == 'train',
                 'Real dataset must be the training split')
        real_subjects = tuple(real_train.subject_ids)
        _require(len(real_subjects) == count, 'Real subject metadata length differs')
        synthetic_subjects = np.asarray(conditions['subject_id'])
        _require(synthetic_subjects.shape == (count,) and synthetic_subjects.dtype.kind in 'US'
                 and all(str(subject) for subject in synthetic_subjects),
                 'Malformed synthetic subject metadata')
        _require(set(synthetic_subjects.tolist()) <= set(real_subjects),
                 'Synthetic bank contains a non-training subject')
        self._xy = np.array(conditions['xy_pixels'], dtype=np.float32, copy=True)
        _require(self._xy.shape == (count, 2) and np.isfinite(self._xy).all(),
                 'Malformed or nonfinite synthetic pixel coordinates')
        self._xy.flags.writeable = False
        self._half = half
        self._pool = pool
        self._synthetic_rows = half if arm.startswith('real_plus_half_') else np.arange(count)
        self._generator = None if arm.endswith('_pool') or arm == 'real_duplicate' else arm[-2:]
        needed = set(GENERATORS) if arm.endswith('_pool') else (
            {self._generator} if self.spec['synthetic_count'] else set())
        self._banks = {}
        for name in sorted(needed):
            _require(name in banks, f'Missing synthetic bank: {name}')
            bank = banks[name]
            _require(getattr(bank, 'shape', None) == (count, 128, 500)
                     and np.dtype(bank.dtype) == np.dtype('float32'),
                     f'Synthetic bank shape or dtype differs: {name}')
            self._banks[name] = bank
        n_real = self.spec['real_count']
        self.subject_ids = tuple(real_subjects[index % count] for index in range(n_real)) + tuple(
            str(synthetic_subjects[index]) for index in self._synthetic_rows
            if self.spec['synthetic_count'])
        self.subjects = tuple(sorted(set(self.subject_ids)))
        _require(len(self.subject_ids) == len(self), 'Arm subject metadata length differs')

    def __len__(self):
        return self.spec['total_count']

    def _position(self, index):
        if isinstance(index, (bool, np.bool_)):
            raise TypeError('Dataset index must be an integer, not Boolean')
        position = operator.index(index)
        if not 0 <= position < len(self):
            raise IndexError('Utility dataset index out of range')
        return position

    def subject_id(self, index):
        return self.subject_ids[self._position(index)]

    def source_selection(self, index):
        """Return row provenance without reading either EEG source."""
        position = self._position(index)
        real_count = self.spec['real_count']
        if position < real_count:
            return dict(kind='real', row=position % self._count)
        row = int(self._synthetic_rows[position - real_count])
        generator = GENERATORS[int(self._pool[row])] if self._generator is None else self._generator
        return dict(kind='synthetic', generator=generator, row=row)

    def __getitem__(self, index):
        source = self.source_selection(index)
        if source['kind'] == 'real':
            eeg, xy = self._real_train[source['row']]
        else:
            eeg = self._banks[source['generator']][source['row']]
            xy = self._xy[source['row']]
        eeg = np.array(eeg, dtype=np.float32, order='C', copy=True)
        xy = np.array(xy, dtype=np.float32, order='C', copy=True)
        _require(eeg.shape == (128, 500) and xy.shape == (2,)
                 and np.isfinite(eeg).all() and np.isfinite(xy).all(),
                 'Malformed or nonfinite utility sample/target')
        return eeg, xy
