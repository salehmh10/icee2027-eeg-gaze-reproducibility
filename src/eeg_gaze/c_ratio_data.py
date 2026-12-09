"""Nested, distributed TRAIN-only selections for the sixty C ratio jobs.

Rows are stratified by subject and nominal gaze cell (including stimulus-off
cell -1). Within a stratum, progressively bisected source-index intervals
spread selections through the available archive order. No EEG is decoded by
selection, auditing, or dataset construction. Measured coordinates remain the
original labels; nominal cells are used only for sampling and its audit.
"""
from __future__ import annotations

import csv
import hashlib
import heapq
import io
import json
from pathlib import Path

import numpy as np

from .c_predictor_utility_data import GENERATORS, UtilityDataset, _integer, _indices, _require


SELECTION_SEED = 20261130
REAL_PERCENTAGES = (10, 20, 30)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('utf-8')).hexdigest()


def _metadata(value, *, unique_sources):
    subjects = np.asarray(value['subject_id'])
    _require(subjects.ndim == 1 and len(subjects) > 0 and subjects.dtype.kind in 'US'
             and all(str(s) for s in subjects), 'Malformed subject metadata')
    count = len(subjects)
    source = _indices(value['source_index'], 'source_index', count)
    index = _indices(value['subject_index'], 'subject_index', count)
    cells = _indices(value['stimulus_index'], 'stimulus_index', count)
    _require(np.all(source >= 0) and np.all(index >= 0)
             and np.all((cells >= -1) & (cells < 25)), 'Out-of-range selection metadata')
    _require(not unique_sources or len(set(source.tolist())) == count,
             'Real TRAIN source rows must be unique')
    mapping = {}
    reverse = {}
    for name, number in zip(subjects.tolist(), index.tolist()):
        _require(mapping.setdefault(name, number) == number
                 and reverse.setdefault(number, name) == name,
                 'Subject names and indices do not have a one-to-one mapping')
    xy = np.array(value['xy_pixels'], dtype=np.float32, copy=True)
    _require(xy.shape == (count, 2) and np.isfinite(xy).all(), 'Malformed pixel targets')
    return dict(source_index=source, subject_id=subjects.astype(str),
                subject_index=index, stimulus_index=cells, xy_pixels=xy)


def _metadata_signature(value):
    return _digest({key: array.tolist() for key, array in value.items()})


def load_real_metadata(root, real_train, spec=None):
    """Align frozen nominal cells and original target labels to outer TRAIN.

    All generator inner roles belong to this same outer TRAIN. Their metadata
    may therefore be used here; no outer validation/test labels or EEG are read.
    The source loader independently verifies the original A/B split contract.
    """
    from .c_generator_data import SPLIT_RELATIVE, _read_bound, load_generator_split
    root = Path(root).resolve()
    _require(getattr(real_train, 'split', None) == 'train', 'Expected original TRAIN view')
    spec = load_generator_split(root) if spec is None else spec
    _require(Path(spec.root).resolve() == root
             and spec.archive_sha256 == real_train.archive_sha256,
             'Generator metadata and real TRAIN archive differ')
    relative = f'{SPLIT_RELATIVE}/assignments.csv'
    payload = _read_bound(root / relative, spec.input_sha256[relative])
    assignments = list(csv.DictReader(io.StringIO(payload.decode('utf-8'))))
    indexed = {}
    points = set()
    for row in assignments:
        source = int(row['sample_index'])
        _require(source not in indexed and row['inner_split'] in ('train', 'validation', 'test'),
                 'Repeated source or unsupported generator inner role')
        x, y = row['nominal_x'].strip(), row['nominal_y'].strip()
        _require(bool(x) == bool(y), 'Incomplete nominal gaze metadata')
        point = (float(x), float(y)) if x else None
        _require(point is None or np.isfinite(point).all(), 'Nonfinite nominal gaze metadata')
        if point is not None:
            points.add(point)
        indexed[source] = (row['subject_id'], point)
    _require(len(points) == 25, 'Expected the original 25 nominal gaze points')
    _require(set(indexed) == set(map(int, real_train.indices)),
             'Generator assignment universe differs from original outer TRAIN')
    point_index = {point: number for number, point in enumerate(sorted(points))}
    cells = []
    for source, subject in zip(real_train.indices, real_train.subject_ids):
        name, point = indexed[int(source)]
        _require(name == subject and name in spec.subject_to_index,
                 'Real TRAIN identity disagrees with generator split metadata')
        cells.append(-1 if point is None else point_index[point])
    result = dict(source_index=real_train.indices, subject_id=np.asarray(real_train.subject_ids),
                  subject_index=np.asarray([spec.subject_to_index[s] for s in real_train.subject_ids]),
                  stimulus_index=np.asarray(cells),
                  xy_pixels=np.stack([real_train.target_xy(i) for i in range(len(real_train))]))
    return _metadata(result, unique_sources=True)


def _groups(metadata):
    keys = sorted(set(zip(metadata['subject_index'].tolist(), metadata['stimulus_index'].tolist())))
    groups = [np.flatnonzero((metadata['subject_index'] == subject)
                            & (metadata['stimulus_index'] == cell)) for subject, cell in keys]
    return keys, groups


def _spread_order(rows, source_indices, rng):
    """A nested traversal of source order, splitting the longest unused span.

    Random choices only break equal lengths and the two central positions of
    even spans. Every prefix is distributed across source order rather than a
    contiguous first block; all rows eventually occur exactly once.
    """
    rows = rows[np.lexsort((rows, source_indices[rows]))]
    spans = []

    def add(start, stop):
        if start < stop:
            heapq.heappush(spans, (-(stop - start), float(rng.random()), start, stop))

    add(0, len(rows))
    chosen = []
    while spans:
        _, _, start, stop = heapq.heappop(spans)
        width = stop - start
        middle = start + width // 2
        if width % 2 == 0:
            middle -= int(rng.integers(2))
        chosen.append(int(rows[middle]))
        add(start, middle)
        add(middle + 1, stop)
    return np.asarray(chosen, dtype=np.int64)


def _nested_rows(metadata, targets, seed):
    keys, groups = _groups(metadata)
    sizes = np.asarray([len(group) for group in groups], dtype=np.int64)
    count = int(sizes.sum())
    rng = np.random.default_rng(seed)
    orders = [_spread_order(group, metadata['source_index'], rng) for group in groups]
    quotas = np.zeros(len(groups), dtype=np.int64)
    result = {}
    for target in sorted(set(targets)):
        _require(0 < target <= count, 'Selection count is outside the source universe')
        # Give every available stratum a representative whenever the budget
        # permits it. This lower bound is explicit in the distribution audit.
        if target >= len(groups):
            quotas = np.maximum(quotas, 1)
        _require(int(quotas.sum()) <= target, 'Nested minimum quotas exceed requested count')
        tie_order = rng.permutation(len(groups))
        # Integer deficits avoid floating-point ties and apportion additions
        # around the full-source proportions while never removing earlier rows.
        for _ in range(target - int(quotas.sum())):
            deficits = target * sizes - count * quotas
            deficits[quotas == sizes] = np.iinfo(np.int64).min
            chosen = int(tie_order[np.argmax(deficits[tie_order])])
            quotas[chosen] += 1
        rows = sorted(int(row) for order, quota in zip(orders, quotas) for row in order[:int(quota)])
        result[target] = rows
    return result


def _xy_summary(xy):
    return dict(mean=np.mean(xy, axis=0, dtype=np.float64).tolist(),
                std=np.std(xy.astype(np.float64), axis=0).tolist(),
                quantile_probabilities=[0, .1, .25, .5, .75, .9, 1],
                quantiles=np.quantile(xy.astype(np.float64), [0, .1, .25, .5, .75, .9, 1],
                                      axis=0).tolist())


def _audit(metadata, rows):
    count, chosen_count = len(metadata['source_index']), len(rows)
    chosen = np.zeros(count, dtype=bool)
    chosen[rows] = True
    keys, groups = _groups(metadata)
    names = dict(zip(metadata['subject_index'].tolist(), metadata['subject_id'].tolist()))
    strata = []
    for (subject, cell), group in zip(keys, groups):
        ordered = group[np.lexsort((group, metadata['source_index'][group]))]
        ranks = np.flatnonzero(chosen[ordered])
        selected = int(len(ranks))
        ideal = len(group) * chosen_count / count
        gaps = np.diff(np.r_[-1, ranks, len(group)]) - 1
        strata.append(dict(subject_id=names[subject], subject_index=subject, stimulus_index=cell,
                           source_count=len(group), selected_count=selected,
                           source_proportion=len(group) / count,
                           selected_proportion=selected / chosen_count,
                           expected_selected_count=ideal, count_deviation=selected - ideal,
                           proportion_deviation=selected / chosen_count - len(group) / count,
                           selected_source_order_quartiles=np.bincount(
                               np.minimum(3, ranks * 4 // len(group)), minlength=4).tolist(),
                           largest_unselected_source_order_gap=int(gaps.max())))
    margins = {}
    for name in ('subject_index', 'stimulus_index'):
        values = metadata[name]
        margins[name] = [dict(value=int(value), source_count=int((values == value).sum()),
                              selected_count=int(((values == value) & chosen).sum()),
                              source_proportion=float((values == value).mean()),
                              selected_proportion=float((values[rows] == value).mean()))
                         for value in sorted(set(values.tolist()))]
    return dict(source_count=count, selected_count=chosen_count,
                rows_sha256=_digest(rows),
                source_indices_sha256=_digest(metadata['source_index'][rows].tolist()),
                source_strata=len(groups), represented_strata=sum(r['selected_count'] > 0 for r in strata),
                max_abs_stratum_count_deviation=max(abs(r['count_deviation']) for r in strata),
                max_abs_stratum_proportion_deviation=max(abs(r['proportion_deviation']) for r in strata),
                strata=strata, margins=margins,
                source_xy_pixels=_xy_summary(metadata['xy_pixels']),
                selected_xy_pixels=_xy_summary(metadata['xy_pixels'][rows]))


def _checked_metadata(real_metadata, conditions):
    real = _metadata(real_metadata, unique_sources=True)
    synthetic = _metadata(conditions, unique_sources=False)
    count = len(real['source_index'])
    _require(count == len(synthetic['source_index']), 'Real TRAIN and bank universes differ in size')
    lookup = {int(source): i for i, source in enumerate(real['source_index'])}
    for row, source in enumerate(synthetic['source_index']):
        _require(int(source) in lookup, 'Synthetic condition has a source outside real TRAIN')
        position = lookup[int(source)]
        for field in ('subject_id', 'subject_index', 'stimulus_index'):
            _require(real[field][position] == synthetic[field][row],
                     f'Synthetic condition {field} disagrees with its TRAIN source')
        _require(np.array_equal(real['xy_pixels'][position], synthetic['xy_pixels'][row]),
                 'Synthetic condition label disagrees with its TRAIN source')
    return real, synthetic


def make_selections(real_metadata, conditions, seed=SELECTION_SEED):
    """Return reproducible JSON-compatible selections and distribution audits."""
    seed = _integer(seed, 'seed')
    _require(seed >= 0, 'Seed must be nonnegative')
    real, synthetic = _checked_metadata(real_metadata, conditions)
    count = len(real['source_index'])
    real_counts = {p: (count * p + 50) // 100 for p in REAL_PERCENTAGES}
    _require(min(real_counts.values()) > 0 and max(real_counts.values()) < count,
             'Source universe is too small for the three ratios')
    real_choices = _nested_rows(real, list(real_counts.values()), seed)
    synthetic_choices = _nested_rows(synthetic, [count - n for n in real_counts.values()], seed + 1)
    fractions = {}
    for percentage in REAL_PERCENTAGES:
        n_real = real_counts[percentage]
        real_rows = real_choices[n_real]
        synthetic_rows = synthetic_choices[count - n_real]
        fractions[f'r{percentage}'] = dict(real_percent=percentage, real_count=n_real,
            synthetic_count=count - n_real, real_rows=real_rows, synthetic_rows=synthetic_rows,
            real_audit=_audit(real, real_rows), synthetic_audit=_audit(synthetic, synthetic_rows))
    result = dict(schema_version=1, algorithm='nested_minimum_coverage_integer_deficit_source_bisection_v1',
                  seed=seed, source_count=count, full_mixed_count=count,
                  real_metadata_sha256=_metadata_signature(real),
                  synthetic_metadata_sha256=_metadata_signature(synthetic), fractions=fractions,
                  source_split='original_outer_train', outer_validation_used=False, outer_test_used=False,
                  nominal_cells_only_for_sampling=True, labels='original_measured_xy_pixels',
                  nesting=dict(real='r10_subset_r20_subset_r30', synthetic='r30_subset_r20_subset_r10'),
                  spread_order='source_index_then_condition_row; progressively bisected unused intervals')
    result['selection_sha256'] = _digest(result)
    return result


def _validate_integrity(selection):
    _require(isinstance(selection, dict) and selection.get('schema_version') == 1,
             'Unsupported ratio selection schema')
    actual = dict(selection)
    expected = actual.pop('selection_sha256', None)
    _require(isinstance(expected, str) and expected == _digest(actual), 'Frozen ratio selection changed')


def validate_selections(real_metadata, conditions, selection):
    """Verify every frozen row, audit and hash against deterministic regeneration."""
    _validate_integrity(selection)
    expected = make_selections(real_metadata, conditions, selection['seed'])
    _require(selection == expected, 'Frozen ratio selection differs from the source metadata or algorithm')
    return selection


def arm_specs(selection):
    """Three same-real-subset controls plus twelve fixed-total mixtures."""
    _validate_integrity(selection)
    rows = []
    for percentage in REAL_PERCENTAGES:
        fraction = f'r{percentage}'
        spec = selection['fractions'][fraction]
        common = dict(fraction=fraction, real_percent=percentage, real_count=spec['real_count'])
        rows.append(dict(id=f'real_only_{fraction}', **common, generator=None,
                         synthetic_count=0, total_count=spec['real_count']))
        for generator in GENERATORS:
            rows.append(dict(id=f'mixed_{fraction}_{generator}', **common, generator=generator,
                             synthetic_count=spec['synthetic_count'],
                             total_count=selection['full_mixed_count']))
    return rows


class RatioDataset(UtilityDataset):
    """Lazy original-unit view; never substitute a nominal cell for its label."""

    def __init__(self, real_train, banks, conditions, arm, selection, real_metadata=None):
        _validate_integrity(selection)
        count = selection['source_count']
        _require(getattr(real_train, 'split', None) == 'train' and len(real_train) == count,
                 'Ratio real source must be the full original TRAIN split')
        _require(real_metadata is not None, 'Verified real TRAIN metadata are required')
        validate_selections(real_metadata, conditions, selection)
        real, synthetic = _checked_metadata(real_metadata, conditions)
        _require(np.array_equal(real['source_index'], real_train.indices)
                 and tuple(real['subject_id']) == tuple(real_train.subject_ids),
                 'Real dataset source order or identities differ from selected TRAIN metadata')
        _require(tuple(getattr(real_train, 'channel_names', ())) == self.channel_names,
                 'Real dataset channel order differs')
        specs = {row['id']: row for row in arm_specs(selection)}
        _require(isinstance(arm, str) and arm in specs, f'Unknown ratio arm: {arm}')
        self.arm, self.spec = arm, dict(specs[arm])
        self._count, self._real_train = count, real_train
        fraction = selection['fractions'][self.spec['fraction']]
        self._real_rows = np.asarray(fraction['real_rows'], dtype=np.int64)
        self._synthetic_rows = np.asarray(fraction['synthetic_rows'] if self.spec['synthetic_count'] else [],
                                          dtype=np.int64)
        self._real_rows.flags.writeable = self._synthetic_rows.flags.writeable = False
        self._generator = self.spec['generator']
        self._xy = synthetic['xy_pixels']
        self._xy.flags.writeable = False
        self._banks = {}
        if self._generator is not None:
            _require(self._generator in banks, f'Missing synthetic bank: {self._generator}')
            bank = banks[self._generator]
            _require(getattr(bank, 'shape', None) == (count, 128, 500)
                     and np.dtype(bank.dtype) == np.dtype('float32'),
                     'Synthetic bank shape or dtype differs')
            self._banks[self._generator] = bank
        self.subject_ids = tuple(real['subject_id'][self._real_rows]) + tuple(
            synthetic['subject_id'][self._synthetic_rows])
        self.subjects = tuple(sorted(set(self.subject_ids)))
        _require(len(self.subject_ids) == len(self), 'Ratio dataset subject count differs')

    def source_selection(self, index):
        position = self._position(index)
        if position < self.spec['real_count']:
            return dict(kind='real', row=int(self._real_rows[position]))
        return dict(kind='synthetic', generator=self._generator,
                    row=int(self._synthetic_rows[position - self.spec['real_count']]))

    def target_xy(self, index, *, dtype=np.float32):
        source = self.source_selection(index)
        target = self._real_train.target_xy(source['row']) if source['kind'] == 'real' else self._xy[source['row']]
        return np.array(target, dtype=dtype, copy=True)
