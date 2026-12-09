"""Selected-row development access and fit-only preprocessing for new routes.

Only the existing sealed-test loader can open source arrays. No source-array
materialization, held-out subject calibration or per-window demeaning occurs.
"""
from __future__ import annotations

import numpy as np

from .development_data import CHANNEL_NAMES, load_development_split
from .part_b_data import DevelopmentView, _fit_positions
from .research_routes_common import ROOT, canonical_hash, partition_names, require


def open_views(prepared, profile, fold=None):
    names = partition_names(profile, fold)
    data = prepared['data']
    bases, views = [], []
    try:
        for role, name in zip(('train', 'validation'), names):
            source = 'validation' if name == 'validation' else 'train'
            base = load_development_split(data['archive_path'], ROOT / data['split_dir'], source)
            bases.append(base)
            expected = prepared['partitions'][name]
            lookup = {base.source_index(i): i for i in range(len(base))}
            require(set(expected['indices']) <= set(lookup), 'Partition rows outside authorized base')
            positions = [lookup[index] for index in expected['indices']]
            # "screen" here is the legacy view's source-split guard, not the
            # new research profile. True profile/fold is independently bound.
            view = DevelopmentView(base, positions,
                                   profile='full' if profile == 'full' else 'screen', role=role)
            require(list(view.subject_ids) == expected['subject_ids']
                    and list(map(int, view.indices)) == expected['indices'], 'View alignment changed')
            require(base.archive_sha256 == data['archive_sha256'], 'Source hash differs')
            views.append(view)
        require(not set(views[0].subject_ids) & set(views[1].subject_ids), 'Subjects overlap')
        return tuple(views)
    except BaseException:
        for base in bases:
            base.close()
        raise


def fit_transform(view, config, partition_binding):
    require(isinstance(view, DevelopmentView) and view.split == 'train'
            and view.source_split == 'train' and not view._closed,
            'Transform/anchor fitting requires current training view')
    require(tuple(view.channel_names) == CHANNEL_NAMES, 'Channel order differs')
    name = config['preprocessing']
    require(name in ('raw', 'train_rms'), 'Unregistered preprocessing')
    scale = np.ones(128, dtype=np.float64)
    positions = ()
    if name == 'train_rms':
        positions = _fit_positions(view, 512)
        squares, count = np.zeros(128, dtype=np.float64), 0
        for position in positions:
            eeg, _ = view[position]
            values = np.asarray(eeg, dtype=np.float64)
            squares += np.einsum('ct,ct->c', values, values)
            count += values.shape[1]
        scale = np.maximum(np.sqrt(squares / count), 1e-8)
    anchors = None
    if config['route'] == 'route4':
        # Every variant uses the same transform state; only the population
        # head consumes these anchors. XY remains continuous and unmodified.
        targets = np.asarray([view[i][1] for i in range(len(view))], dtype=np.float64)
        quantiles = config['population_head']['quantiles']
        coordinates = np.quantile(targets, quantiles, axis=0)
        anchors = [[float(x), float(y)] for x in coordinates[:, 0] for y in coordinates[:, 1]]
    return {'schema_version': 1, 'preprocessing': name, 'rms_scale': scale.tolist(),
            'demean': False, 'resampling': False, 'channels': list(CHANNEL_NAMES),
            'time_samples': 500, 'sampling_hz': 500, 'fit_partition_sha256': partition_binding,
            'fit_scale_source_indices': [view.source_index(i) for i in positions],
            'fit_subjects': sorted(set(view.subject_ids)), 'anchors': anchors,
            'anchor_source': 'Current training measured XY quantiles only' if anchors else None,
            'test_arrays_accessed': False, 'test_evaluated': False}


def validate_transform(state, config, partition_binding):
    require(state.get('schema_version') == 1 and state.get('preprocessing') == config['preprocessing']
            and state.get('fit_partition_sha256') == partition_binding,
            'Transform does not bind current fit partition')
    require(state.get('channels') == list(CHANNEL_NAMES) and state.get('time_samples') == 500
            and state.get('sampling_hz') == 500
            and state.get('test_arrays_accessed') is False and state.get('test_evaluated') is False
            and state.get('demean') is False and state.get('resampling') is False,
            'Unexpected signal transformation')
    scale = np.asarray(state['rms_scale'], dtype=np.float64)
    require(scale.shape == (128,) and np.isfinite(scale).all() and (scale > 0).all(), 'Invalid scale')
    if config['preprocessing'] == 'raw':
        require(np.array_equal(scale, np.ones(128)), 'Raw input must retain unit scale')
    if config['route'] == 'route4':
        anchors = np.asarray(state.get('anchors'), dtype=np.float64)
        require(anchors.shape == (25, 2) and np.isfinite(anchors).all(), 'Invalid training anchors')
    return canonical_hash(state)


class TransformedDataset:
    """Fast fixed scale application; no fitting inside __getitem__."""
    def __init__(self, view, state):
        self.view = view
        self.scale = np.asarray(state['rms_scale'], dtype=np.float32)[:, None]

    def __len__(self):
        return len(self.view)

    def __getitem__(self, index):
        eeg, target = self.view[index]
        result = np.ascontiguousarray(eeg / self.scale, dtype=np.float32)
        require(result.shape == (128, 500) and np.isfinite(result).all(), 'Invalid transformed window')
        return result, target
