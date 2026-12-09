"""Pure diagnostics for conditional generators; no fitting or model loading.

Effects quantify conditional sensitivity, not causal physiology or automatic
quality acceptance. Undefined ratios/cosines are null, never invented zeros.
"""
from __future__ import annotations

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(value, name):
    a = np.asarray(value)
    require(a.dtype.kind in 'iuf' and np.isfinite(a).all(), f'Nonfinite/non-numeric {name}')
    return a


def condition_permutations(subjects, cells, seed):
    """Gaze derangement within person; one-to-one subject derangement.

    Input must contain exactly one row per person/cell. Coordinates are moved
    as intact pairs. Subject swap preserves each row's exact gaze.
    """
    subjects, cells = np.asarray(subjects), np.asarray(cells)
    require(subjects.ndim == 1 and cells.shape == subjects.shape, 'Malformed panel labels')
    people = np.unique(subjects)
    require(len(people) >= 2, 'At least two people required')
    rng = np.random.default_rng(seed)
    gaze_rows = np.arange(len(subjects))
    for person in people:
        rows = np.flatnonzero(subjects == person)
        require(len(rows) >= 2 and len(np.unique(cells[rows])) == len(rows),
                'One panel row per subject/cell is required')
        order = rng.permutation(rows)
        gaze_rows[order] = np.roll(order, int(rng.integers(1, len(rows))))
    order = rng.permutation(people)
    mapped = dict(zip(order.tolist(), np.roll(order, 1).tolist()))
    swapped = np.asarray([mapped[int(s)] for s in subjects], dtype=np.int64)
    require(np.all(cells[gaze_rows] != cells) and np.all(subjects[gaze_rows] == subjects),
            'Gaze permutation changed identity or retained a cell')
    require(np.all(swapped != subjects), 'Subject permutation retained identity')
    return gaze_rows, swapped


def row_noise(seed, repeat, level, rows, shape=(128, 500)):
    """Independent of batch size, resume point, candidate and condition arm."""
    return np.stack([np.random.default_rng(np.random.SeedSequence(
        [int(seed), int(repeat), int(level), int(row)])).standard_normal(shape, dtype=np.float32)
        for row in rows])


def make_noisy_pair(clean, noise, *, family, level, alpha_bar=None):
    """Exact velocity targets used by the existing diffusion/flow trainers."""
    import torch
    require(clean.shape == noise.shape and 0 < level < 1, 'Invalid noising inputs')
    if family == 'diffusion':
        require(alpha_bar is not None, 'Diffusion schedule required')
        index = round(level * (len(alpha_bar) - 1))
        a = alpha_bar[index].to(device=clean.device, dtype=clean.dtype)
        noisy = a.sqrt() * clean + (1 - a).sqrt() * noise
        target = a.sqrt() * noise - (1 - a).sqrt() * clean
        t = torch.full((len(clean),), index, dtype=torch.long, device=clean.device)
    elif family == 'flow':
        # Flow t=0 is noise and t=1 is data; level is the noise fraction.
        value = 1 - level
        noisy, target = value * clean + level * noise, clean - noise
        t = torch.full((len(clean),), value, dtype=clean.dtype, device=clean.device)
    else:
        raise ValueError('Unknown generator family')
    return noisy, target, t


def paired_losses(model, noisy, target, t, gaze, subjects, wrong_gaze, wrong_subjects):
    import torch
    require(not model.training, 'Audit requires model.eval()')
    values = []
    with torch.inference_mode(), torch.autocast(device_type=noisy.device.type, enabled=False):
        for g, s in ((gaze, subjects), (wrong_gaze, subjects), (gaze, wrong_subjects)):
            prediction = model(noisy, t, g, s)
            require(prediction.shape == target.shape and bool(torch.isfinite(prediction).all()),
                    'Invalid denoiser output')
            values.append((prediction.float() - target.float()).square().flatten(1).mean(1).cpu().numpy())
    return np.stack(values, axis=-1).astype(np.float64)


def cluster_summary(values, groups, *, seed=0, bootstrap=1999):
    values = finite(values, 'cluster values').astype(np.float64)
    groups = np.asarray(groups)
    require(values.ndim == 1 and len(values) > 0 and groups.shape == values.shape,
            'Cluster labels must align with values')
    unique = np.unique(groups)
    means = np.array([values[groups == g].mean() for g in unique])
    ci = None
    if len(means) >= 2:
        rng = np.random.default_rng(seed)
        sampled = means[rng.integers(len(means), size=(bootstrap, len(means)))].mean(axis=1)
        ci = np.quantile(sampled, [.025, .975]).tolist()
    return dict(equal_cluster_mean=float(means.mean()), row_mean=float(values.mean()),
                ci95_equal_cluster_mean=ci, cluster_count=len(means), row_count=len(values),
                positive_cluster_fraction=float(np.mean(means > 0)),
                cluster_means={str(g): float(v) for g, v in zip(unique, means)},
                interval_scope='Exploratory component bootstrap; no multiplicity correction')


def denoising_summary(losses, groups, levels, *, seed=0, bootstrap=1999):
    values = finite(losses, 'denoising losses')
    require(values.ndim == 4 and values.shape[1] == len(levels) and values.shape[-1] == 3,
            'Expected repeat x level x row x three-condition losses')
    rows = []
    pooled = values.mean(axis=(0, 1))
    entries = [(str(level), values[:, i].mean(0)) for i, level in enumerate(levels)]
    for label, a in [*entries, ('all_levels', pooled)]:
        for column, arm in ((1, 'gaze_swap'), (2, 'subject_swap')):
            delta = a[:, column] - a[:, 0]
            stats = cluster_summary(delta, groups, seed=seed, bootstrap=bootstrap)
            baseline = float(a[:, 0].mean())
            rows.append(dict(level=label, arm=arm, correct_mse=baseline,
                wrong_mse=float(a[:, column].mean()), delta=stats,
                relative_delta_percent=None if baseline <= 1e-15 else 100 * float(delta.mean()) / baseline))
    return rows


def choose_grid(conditions, nominal, axis_fractions):
    """Nine common *measured TRAIN* coordinates, one medoid per selected cell.

    Duplicated production conditions are de-duplicated before choosing medoids.
    Nominal coordinates determine coverage only, never generator input.
    """
    nominal = finite(nominal, 'nominal grid').astype(float)
    require(nominal.shape == (25, 2), 'Expected25 nominal gaze positions')
    axes = [np.unique(nominal[:, axis]) for axis in range(2)]
    # The actual25-position task is irregular, not a5x5 Cartesian grid.
    # Its corners, edge midpoints and center form an observed3x3 subset.
    fractions = finite(axis_fractions, 'grid fractions')
    require(fractions.ndim == 1 and len(np.unique(fractions)) == len(fractions)
            and np.all((fractions >= 0) & (fractions <= 1)), 'Invalid grid fractions')
    anchors = [a.min() + (a.max()-a.min()) * fractions for a in axes]
    selected = [i for i, xy in enumerate(nominal)
                if np.isclose(xy[0], anchors[0], rtol=0, atol=1e-9).any()
                and np.isclose(xy[1], anchors[1], rtol=0, atol=1e-9).any()]
    require(len(selected) == len(fractions) ** 2, 'Requested grid subset is not present in nominal positions')
    source = np.asarray(conditions['source_index'])
    _, unique = np.unique(source, return_index=True)
    target, normalized, origin = [], [], []
    for cell in selected:
        rows = unique[np.asarray(conditions['stimulus_index'])[unique] == cell]
        require(len(rows) > 0, 'Grid cell has no TRAIN condition')
        xy = finite(conditions['xy_pixels'][rows], 'TRAIN gaze')
        distance = np.sum((xy - np.median(xy, axis=0)) ** 2, axis=1)
        winner = rows[np.lexsort((source[rows], distance))[0]]
        target.append(conditions['xy_pixels'][winner])
        normalized.append(conditions['xy_normalized'][winner])
        origin.append(int(source[winner]))
    edges = []
    for axis in (0, 1):
        other = 1 - axis
        for coordinate in np.unique(nominal[selected, other]):
            ids = [j for j, cell in enumerate(selected) if nominal[cell, other] == coordinate]
            ids.sort(key=lambda j: nominal[selected[j], axis])
            edges.extend((a, b, axis) for a, b in zip(ids[:-1], ids[1:]))
    # Distance to nearest observed training gaze for every person/target.
    support = []
    for s in np.unique(conditions['subject_index']):
        xy = conditions['xy_pixels'][unique[np.asarray(conditions['subject_index'])[unique] == s]]
        distances = np.sqrt(((np.asarray(target)[:, None] - xy[None]) ** 2).sum(-1)).min(1)
        support.append(distances)
    return dict(cells=np.array(selected, dtype=np.int64), xy_pixels=np.asarray(target, dtype=np.float64),
        xy=np.asarray(normalized, dtype=np.float32), source_index=np.asarray(origin, dtype=np.int64),
        edges=np.asarray(edges, dtype=np.int64), nearest_train_gaze_pixels=np.asarray(support))


def decoder_masks(panel_sources, reference_sources, train_sources, group_by_source):
    train = set(map(int, train_sources))
    require(len(train) == len(train_sources), 'Predictor training selection has duplicates')
    train_groups = {group_by_source[i] for i in train}
    result = {}
    for prefix, sources in (('panel', panel_sources), ('reference', reference_sources)):
        sources = np.asarray(sources)
        result[prefix + '_row_heldout'] = np.array([int(s) not in train for s in sources])
        result[prefix + '_block_heldout'] = np.array([group_by_source[int(s)] not in train_groups for s in sources])
        require(np.all(~result[prefix + '_block_heldout'] | result[prefix + '_row_heldout']),
                'Block exclusion contradicts row exclusion')
    require(result['panel_row_heldout'].any() and result['reference_row_heldout'].any(),
            'No predictor-held-out validation rows')
    return result


def compact_features(eeg):
    """896 original-unit features, without costly channel-correlation matrices."""
    from .c_generator_validation_metrics import extract_features
    f = extract_features(eeg, include_channel_correlation=False)
    return np.concatenate((f['mean'], np.log(np.maximum(f['std'], 1e-12)),
        np.log(np.maximum(f['bandpower'], 1e-12)).reshape(len(eeg), -1)), axis=1).astype(np.float64)


def _rms(a):
    return np.sqrt(np.mean(np.square(a), axis=-1))


def _cosine(a, b):
    norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    valid = norms > 1e-12
    v = np.sum(a * b, axis=-1)
    return None if not valid.any() else float(np.mean(np.clip(v[valid] / norms[valid], -1, 1)))


def sweep_summary(features, real_features, edges):
    """Input repeat x subject x point x feature; shared z within each repeat."""
    features, real = finite(features, 'grid features'), finite(real_features, 'real features')
    require(features.ndim == 4 and features.shape[0] == 2 and real.ndim == 2
            and features.shape[-1] == real.shape[-1], 'Invalid sweep feature shapes')
    scale = real.std(axis=0)
    keep = scale > 1e-8
    require(keep.any(), 'Real diagnostic features have no variance')
    x = features[..., keep] / scale[keep]
    edges = np.asarray(edges)
    delta = x[:, :, edges[:, 1]] - x[:, :, edges[:, 0]]
    gaze_effect = float(_rms(delta).mean())
    noise_effect = float(_rms(x[1] - x[0]).mean())
    pairs = [(a, b) for a in range(x.shape[1]) for b in range(a + 1, x.shape[1])]
    identity_effect = float(np.mean([_rms(x[:, a] - x[:, b]).mean() for a, b in pairs]))
    return dict(gaze_feature_rms=gaze_effect, subject_feature_rms=identity_effect,
        noise_feature_rms=noise_effect,
        gaze_to_noise_ratio=None if noise_effect <= 1e-12 else gaze_effect / noise_effect,
        subject_to_noise_ratio=None if noise_effect <= 1e-12 else identity_effect / noise_effect,
        gaze_response_cosine_across_seeds=_cosine(delta[0], delta[1]),
        feature_count=int(keep.sum()),
        interpretation='Sensitivity only; larger changes do not establish fidelity. Two seeds are exploratory.')


def sweep_prediction_summary(predictions, targets, edges, pixels_per_mm=2.):
    p, g = finite(predictions, 'grid predictions'), finite(targets, 'grid targets')
    require(p.ndim == 4 and p.shape[2:] == (len(g), 2), 'Invalid grid predictions')
    e = np.asarray(edges)
    actual = p[:, :, e[:, 1]] - p[:, :, e[:, 0]]
    wanted = g[e[:, 1]] - g[e[:, 0]]
    require(np.all(np.sum(wanted ** 2, axis=-1) > 0), 'Zero-length requested gaze edge')
    broadcast = np.broadcast_to(wanted, actual.shape)
    gain = np.sum(actual * wanted, axis=-1) / np.sum(wanted ** 2, axis=-1)
    axes = {}
    for axis, name in ((0, 'horizontal'), (1, 'vertical')):
        use = e[:, 2] == axis
        axes[name] = dict(mean_displacement_gain=float(gain[:, :, use].mean()),
            correct_direction_percent=float(100 * np.mean(actual[:, :, use, axis] * wanted[use, axis] > 0)))
    return dict(mean_displacement_gain=float(gain.mean()),
        displacement_cosine=_cosine(actual, broadcast),
        displacement_coordinate_rmse_mm=float(np.sqrt(np.mean((actual - wanted) ** 2)) / pixels_per_mm),
        identity_prediction_spread_mm=float(np.sqrt(np.mean(np.var(p, axis=1))) / pixels_per_mm),
        axes=axes, interpretation='Gain1 means requested displacement; gain0 means no decoded gaze response.')


def identity_profile_summary(generated, real, subjects, cells, selected_cells):
    """Descriptive nearest real feature-profile check; no learned classifier.

    Real profiles use the same nominal gaze subset. Their exact measured gaze
    differs from common sweep targets, so real-reference disagreement is shown.
    """
    generated, real = finite(generated, 'identity grid'), finite(real, 'identity reference')
    subjects, cells = np.asarray(subjects), np.asarray(cells)
    count = len(subjects)
    people = np.unique(subjects)
    require(generated.ndim == 4 and generated.shape[1] == len(people)
            and len(real) == 2 * count, 'Identity profile shapes differ')
    scale = real.std(0)
    keep = scale > 1e-8
    require(keep.any(), 'No variable identity features')
    first, second = [], []
    for s in people:
        mask = (subjects == s) & np.isin(cells, selected_cells)
        require(int(mask.sum()) == len(selected_cells), 'Identity panel lacks a selected cell')
        first.append(real[:count][mask].mean(0))
        second.append(real[count:][mask].mean(0))
    first = np.asarray(first)[:, keep] / scale[keep]
    second = np.asarray(second)[:, keep] / scale[keep]
    fake = generated.mean(axis=(0, 2))[:, keep] / scale[keep]
    distances = _rms(fake[:, None] - first[None])
    reference_distances = _rms(second[:, None] - first[None])
    n = len(people)
    return dict(correct_subject_distance=float(np.diag(distances).mean()),
        wrong_subject_distance=float(distances[~np.eye(n, dtype=bool)].mean()),
        real_reference_distance=float(np.diag(reference_distances).mean()),
        profile_top1_percent=float(100 * np.mean(distances.argmin(1) == np.arange(n))),
        real_reference_top1_percent=float(100 * np.mean(reference_distances.argmin(1) == np.arange(n))),
        subject_count=n, interpretation='Feature-profile matching, not a trained identity accuracy or physiological proof.')
