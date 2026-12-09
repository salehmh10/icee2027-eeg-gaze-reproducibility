"""Frozen equal-weight ensemble arithmetic; no I/O, fitting, Torch or inference.

The caller must establish identical source-row, subject and target alignment
before supplying arrays. This module cannot infer alignment from coordinates.
All calculations use float64 and retain the existing pixel/mm metric meanings.
"""
from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations

import numpy as np

from .regression_metrics import regression_metrics


FAMILY_ORDER = ('N', 'T', 'S', 'P')
FAMILY_EXPERIMENTS = {
    'N': 'tcnet_no_tcn',
    'T': 'tcnet_pretrained',
    'S': 'sf_raw',
    'P': 'population_readout',
}
SEEDS = (11, 22, 33, 44, 55)
METRIC_KEYS = (
    'mse_px2', 'rmse_x_px', 'rmse_y_px', 'coordinate_rmse_px',
    'radial_rmse_px', 'mean_euclidean_px', 'mse_mm2', 'rmse_x_mm',
    'rmse_y_mm', 'coordinate_rmse_mm', 'radial_rmse_mm',
    'mean_euclidean_mm', 'p90_euclidean_px', 'p90_euclidean_mm',
)


def candidate_specs():
    """Return fresh JSON-safe definitions of all 15 predeclared candidates."""
    result = []
    for size in range(1, len(FAMILY_ORDER) + 1):
        for families in combinations(FAMILY_ORDER, size):
            number = len(result) + 1
            result.append({
                'candidate_id': f'e{number:02d}_{"".join(families)}',
                'families': list(families),
                'family_experiments': {name: FAMILY_EXPERIMENTS[name] for name in families},
                'seeds': list(SEEDS),
                'family_count': size,
                'member_count': size * len(SEEDS),
                'family_weights': {name: 1.0 / size for name in families},
                'member_weights': {
                    f'{name}_seed_{seed}': 1.0 / (size * len(SEEDS))
                    for name in families for seed in SEEDS
                },
                'weighting': 'equal_seed_then_equal_family',
            })
    return result


def _xy(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1:] != (2,) or len(array) == 0:
        raise ValueError(f'{name} must be a nonempty N x 2 array')
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must contain finite pixel coordinates')
    return array


def _validated_members(member_predictions, required_families, *, exact):
    if not isinstance(member_predictions, Mapping):
        raise ValueError('member_predictions must map family codes to seed arrays')
    supplied = set(member_predictions)
    required = set(required_families)
    if not supplied <= set(FAMILY_ORDER) or not required <= supplied:
        raise ValueError('Missing required family or unregistered family code')
    if exact and supplied != required:
        raise ValueError('Scoring requires exactly the four registered families')
    validated, expected_shape = {}, None
    for family in FAMILY_ORDER:
        if family not in supplied:
            continue
        members = member_predictions[family]
        if (not isinstance(members, Mapping)
                or len(members) != len(SEEDS)
                or not all(isinstance(seed, (int, np.integer))
                           and not isinstance(seed, (bool, np.bool_)) for seed in members)
                or set(members) != set(SEEDS)):
            raise ValueError(f'{family} requires exactly integer seeds {SEEDS}')
        validated[family] = {}
        for seed in SEEDS:
            array = _xy(members[seed], f'{family}/seed_{seed}')
            if expected_shape is None:
                expected_shape = array.shape
            if array.shape != expected_shape:
                raise ValueError('Every supplied member must have the same N x 2 shape')
            validated[family][seed] = array
    return validated


def _family_bags(validated):
    with np.errstate(over='raise', invalid='raise'):
        return {
            family: np.mean(np.stack([members[seed] for seed in SEEDS]), axis=0,
                            dtype=np.float64)
            for family, members in validated.items()
        }


def _combine_bags(spec, family_bags):
    with np.errstate(over='raise', invalid='raise'):
        return np.mean(np.stack([family_bags[name] for name in spec['families']]),
                       axis=0, dtype=np.float64)


def combine_predictions(candidate_spec, member_predictions):
    """Apply one frozen candidate to its five-seed family arrays.

Only that candidate's families are required. Additional registered families,
if supplied, are validated as well. No selection, fitting or data loading is
performed, so a separately authorized frozen evaluation can reuse this rule.
The complete specification must match candidate_specs(); edited weights fail.
"""
    if not isinstance(candidate_spec, Mapping):
        raise ValueError('candidate_spec must be a frozen candidate definition')
    registry = {row['candidate_id']: row for row in candidate_specs()}
    spec = registry.get(candidate_spec.get('candidate_id'))
    if spec is None or dict(candidate_spec) != spec:
        raise ValueError('Candidate definition differs from the frozen protocol')
    members = _validated_members(member_predictions, spec['families'], exact=False)
    return _combine_bags(spec, _family_bags(members))


def build_ensemble_predictions(member_predictions):
    """Build all 15 predictions from exactly four families and five seeds each."""
    members = _validated_members(member_predictions, FAMILY_ORDER, exact=True)
    bags = _family_bags(members)
    return {spec['candidate_id']: _combine_bags(spec, bags) for spec in candidate_specs()}


def score_prediction(predicted_xy, true_xy, subject_ids, *, pixels_per_mm=2.0):
    """Existing pooled/subject/macro metrics plus linear-interpolated p90.

The pooled p90 is a percentile of all sample Euclidean errors. Macro p90 is
the arithmetic mean of subject-specific p90 values, a different statistic.
"""
    predicted, target = _xy(predicted_xy, 'predicted_xy'), _xy(true_xy, 'true_xy')
    if predicted.shape != target.shape:
        raise ValueError('Prediction and target shapes differ')
    ids = tuple(subject_ids)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        result = regression_metrics(predicted, target, pixels_per_mm=pixels_per_mm,
                                    subject_ids=ids)
        residual = predicted - target
        distance = np.hypot(residual[:, 0], residual[:, 1])
        scale = result['pixels_per_mm']
        result['p90_euclidean_px'] = float(np.percentile(distance, 90, method='linear'))
        result['p90_euclidean_mm'] = result['p90_euclidean_px'] / scale
        identities = np.asarray(ids)
        for subject, row in result['per_subject'].items():
            row['p90_euclidean_px'] = float(np.percentile(
                distance[identities == subject], 90, method='linear'))
            row['p90_euclidean_mm'] = row['p90_euclidean_px'] / scale
        for key in ('p90_euclidean_px', 'p90_euclidean_mm'):
            result['macro_subject'][key] = float(np.mean([
                row[key] for row in result['per_subject'].values()
            ], dtype=np.float64))
    return result


def _mean_sd(rows):
    with np.errstate(over='raise', invalid='raise'):
        return {
            key: {'mean': float(np.mean([row[key] for row in rows], dtype=np.float64)),
                  'sd': float(np.std([row[key] for row in rows], ddof=0, dtype=np.float64))}
            for key in METRIC_KEYS
        }


def _seed_summaries(individual_members):
    summaries = {}
    for family in FAMILY_ORDER:
        rows = [individual_members[f'{family}_seed_{seed}']['metrics'] for seed in SEEDS]
        summaries[family] = {
            'experiment': FAMILY_EXPERIMENTS[family],
            'seeds': list(SEEDS),
            'seed_count': len(SEEDS),
            'standard_deviation_ddof': 0,
            'interpretation': 'Mean and population SD of five individual seed scores; '
                              'these are not scores or uncertainty bounds of the averaged predictor.',
            'pooled': _mean_sd(rows),
            'macro_subject': _mean_sd([row['macro_subject'] for row in rows]),
            'per_subject': {
                subject: {
                    'sample_count': rows[0]['per_subject'][subject]['sample_count'],
                    'metrics': _mean_sd([row['per_subject'][subject] for row in rows]),
                }
                for subject in rows[0]['per_subject']
            },
        }
    return summaries


def _residual_correlations(family_bags, target):
    """Uncentred cosine and cross-MSE of the four averaged family residuals."""
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        residuals = np.stack([(family_bags[name] - target).reshape(-1)
                              for name in FAMILY_ORDER])
        cross = (residuals @ residuals.T) / residuals.shape[1]
        diagonal = np.diag(cross)
        cosine = []
        for row in range(len(FAMILY_ORDER)):
            values = []
            for column in range(len(FAMILY_ORDER)):
                if diagonal[row] == 0.0 or diagonal[column] == 0.0:
                    values.append(None)
                else:
                    denominator = np.sqrt(diagonal[row]) * np.sqrt(diagonal[column])
                    values.append(float(np.clip(cross[row, column] / denominator, -1.0, 1.0)))
            cosine.append(values)
    return {
        'family_order': list(FAMILY_ORDER),
        'predictors': 'Five-seed averaged predictions for each family',
        'residual_definition': 'predicted_xy_px - true_xy_px, flattened across samples and axes',
        'residual_cosine': cosine,
        'residual_cosine_definition': 'Uncentred cosine of flattened residuals; not Pearson correlation.',
        'zero_norm_policy': 'A cosine involving a zero residual norm is null, including its diagonal.',
        'residual_cross_mse_px2': cross.tolist(),
        'residual_cross_mse_definition': 'mean(error_i * error_j) over samples and coordinate axes; '
                                         'diagonal equals pooled coordinate MSE. '
                                         'Equal-family ensemble MSE is the mean of its selected submatrix.',
    }


def score_ensembles(member_predictions, true_xy, subject_ids, *, pixels_per_mm=2.0):
    """Return a JSON-safe, reproducible report for the full frozen 15-candidate set.

Rank actual averaged predictions by pooled coordinate MSE, then number of
individual models, then candidate ID. Ties use exact float comparisons, never
rounded display values or a fitted tolerance. Seed scores stay separate.
"""
    members = _validated_members(member_predictions, FAMILY_ORDER, exact=True)
    target = _xy(true_xy, 'true_xy')
    if target.shape != members[FAMILY_ORDER[0]][SEEDS[0]].shape:
        raise ValueError('Targets and member predictions must have identical shapes')
    ids = tuple(subject_ids)
    bags = _family_bags(members)
    candidates = {}
    for spec in candidate_specs():
        candidates[spec['candidate_id']] = {
            'spec': spec,
            'metrics': score_prediction(_combine_bags(spec, bags), target, ids,
                                        pixels_per_mm=pixels_per_mm),
        }
    ranking = sorted(candidates, key=lambda candidate_id: (
        candidates[candidate_id]['metrics']['mse_px2'],
        candidates[candidate_id]['spec']['member_count'],
        candidate_id,
    ))
    individual_members = {
        f'{family}_seed_{seed}': {
            'family': family,
            'experiment': FAMILY_EXPERIMENTS[family],
            'seed': seed,
            'metrics': score_prediction(members[family][seed], target, ids,
                                        pixels_per_mm=pixels_per_mm),
        }
        for family in FAMILY_ORDER for seed in SEEDS
    }
    return {
        'schema_version': 1,
        'sample_count': len(target),
        'pixels_per_mm': float(pixels_per_mm),
        'candidate_count': len(candidates),
        'individual_member_count': len(individual_members),
        'primary_ranking_metric': 'pooled_mse_px2_of_averaged_predictions',
        'ranking_rule': ['metrics.mse_px2', 'spec.member_count', 'candidate_id'],
        'tie_policy': 'Exact scores only; no rounding or tolerance before sorting.',
        'p90_method': 'numpy.percentile(..., 90, method="linear")',
        'winner_candidate_id': ranking[0],
        'ranking': ranking,
        'candidates': candidates,
        'individual_members': individual_members,
        'seed_summary': _seed_summaries(individual_members),
        'correlations': _residual_correlations(bags, target),
        'interpretation': 'One score per averaged predictor; five-seed mean/SD is reported separately. '
                          'Selection on validation does not establish held-out test performance.',
    }
