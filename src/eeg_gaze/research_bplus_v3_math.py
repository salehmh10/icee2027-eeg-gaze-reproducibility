"""Frozen-model calibration on support from all available recordings.

The feature baseline and person kernels are exactly the B+ v2 definitions.
The recording-aware methods admit two or more support recordings. Their gate
holds out each recording in turn, fitting its transform and residual model on
the other recordings using only the supplied calibration budget.

Even when query rows come from recordings represented in support, the query
cross-kernel intentionally contains the shared person component only. This
preserves the previous modeling hypothesis while changing the sampling split;
it does not introduce a matched-recording correction or train a backbone.
"""
from __future__ import annotations

import numpy as np

from . import research_bplus_v2_math as _v2


METHODS = _v2.METHODS
DEFAULT_FEATURE_CONFIG = dict(_v2.DEFAULT_FEATURE_CONFIG)
DEFAULT_GATE_REGULARIZATION = _v2.DEFAULT_GATE_REGULARIZATION
stable_features = _v2.stable_features


def _recordings(values, count):
    _v2._require(values is not None,
                 'Recording-aware calibration requires support recording IDs')
    array = np.asarray(values)
    _v2._require(array.dtype.kind in 'US' and array.shape == (count,),
                 'Recording IDs must be a support-aligned string vector')
    array = array.astype(str)
    _v2._require(all(value.strip() for value in array.tolist()),
                 'Recording IDs must be nonempty')
    identities = sorted(set(array.tolist()))
    _v2._require(len(identities) >= 2,
                 'At least two support recordings are required')
    _v2._require(all(np.count_nonzero(array == identity) >= 2 for identity in identities),
                 'Each support recording needs at least two rows')
    return array, identities


def _recording_kernel(person, recording_ids, recording_weight):
    same = recording_ids[:, None] == recording_ids[None, :]
    return person + recording_weight * same * person


def _gate_weights(support_pred, residual, support_features, recording_ids, identities,
                  alphas, bandwidth, recording_weight, feature_config,
                  gate_regularization, screen_center, screen_scale):
    corrected = {alpha: np.zeros_like(residual) for alpha in alphas}
    fold_metadata = []
    for held_out in identities:
        train = np.flatnonzero(recording_ids != held_out)
        held = np.flatnonzero(recording_ids == held_out)
        sf = support_features[train] if support_features is not None else None
        qf = support_features[held] if support_features is not None else None
        person, cross, transform = _v2._person_kernels(
            support_pred[train], support_pred[held], sf, qf,
            method='recording_rbf', bandwidth=bandwidth, feature_config=feature_config,
            screen_center=screen_center, screen_scale=screen_scale)
        # In v3 the training fold usually contains several recordings. Only
        # pairs from the same recording share the recording-specific kernel.
        kernel = _recording_kernel(person, recording_ids[train], recording_weight)
        corrections, solver = _v2._solve_path(kernel, residual[train], cross, alphas)
        coverage = np.max(cross, axis=1)
        for alpha in alphas:
            corrected[alpha][held] = corrections[alpha] * coverage[:, None]
        fold_metadata.append({
            'held_out_recording': held_out,
            'training_recordings': sorted(set(recording_ids[train].tolist())),
            'training_rows': train.tolist(), 'held_out_rows': held.tolist(),
            'transform': transform, 'solver': solver,
            'training_kernel': 'person_plus_same_recording_person_component',
            'held_out_cross_kernel': 'person_only',
        })
    row_weights = np.zeros(len(residual), dtype=np.float64)
    for identity in identities:
        selected = recording_ids == identity
        row_weights[selected] = 1.0 / (len(identities) * np.count_nonzero(selected))
    baseline_energy = float(np.sum(row_weights[:, None] * residual * residual))
    weights, evidence = {}, {}
    for alpha in alphas:
        prediction = corrected[alpha]
        cross_energy = float(np.sum(row_weights[:, None] * prediction * residual))
        correction_energy = float(np.sum(row_weights[:, None] * prediction * prediction))
        denominator = correction_energy + gate_regularization * baseline_energy
        weight = (float(np.clip(cross_energy / denominator, 0.0, 1.0))
                  if denominator > 0.0 else 0.0)
        _v2._require(np.isfinite(weight), 'Scalar recording gate became nonfinite')
        weights[alpha] = weight
        evidence[alpha] = {
            'cross_energy': cross_energy, 'correction_energy': correction_energy,
            'baseline_residual_energy': baseline_energy, 'denominator': denominator,
            'zero_correction_fallback': weight == 0.0,
        }
    return weights, {
        'folds': fold_metadata, 'gate_fit': evidence,
        'cross_validation': 'leave_one_support_recording_out',
        'fold_count': len(identities),
        'gate_regularization': gate_regularization,
        'gate_weighting': 'equal_recording_mean_loss_within_the_supplied_K_rows',
        'gate_objective': 'weighted_error_energy + gamma * baseline_residual_energy * beta^2',
        'gate_constraint': '0 <= beta <= 1',
        'coverage': 'maximum_person_RBF_similarity_to_support_per_query_row',
        'fold_coverage_applied': True, 'extra_labels_used': 0,
    }


def calibrate_path(support_pred, support_true, query_pred, *, method, alphas,
                   support_features=None, query_features=None, recording_ids=None,
                   bandwidth=1.0, recording_weight=1.0, feature_config=None,
                   gate_regularization=DEFAULT_GATE_REGULARIZATION,
                   screen_center=(400.0, 300.0), screen_scale=(800.0, 600.0)):
    """Return predictions for each alpha with support-only fit metadata.

    Non-recording methods delegate to the unchanged v2 implementation.
    Recording kernels use ``K_person + eta * same_recording * K_person`` for
    the full support fit and every gate-training fold. Query corrections always
    use ``K_person`` only, regardless of recording overlap with support. The
    optional gate uses one held-out fold per support recording, without any
    additional calibration labels or query labels.
    """
    _v2._require(method in METHODS, 'Unknown B+ v3 calibration method')
    if method not in ('recording_rbf', 'gated_recording_rbf'):
        return _v2.calibrate_path(
            support_pred, support_true, query_pred, method=method, alphas=alphas,
            support_features=support_features, query_features=query_features,
            recording_ids=recording_ids, bandwidth=bandwidth,
            recording_weight=recording_weight, feature_config=feature_config,
            gate_regularization=gate_regularization,
            screen_center=screen_center, screen_scale=screen_scale)
    support = _v2._matrix(support_pred, 'support_pred', 2)
    target = _v2._matrix(support_true, 'support_true', 2)
    query = _v2._matrix(query_pred, 'query_pred', 2)
    _v2._require(support.shape == target.shape, 'Support predictions and labels must align')
    regularizations = _v2._alphas(alphas)
    bandwidth = _v2._nonnegative(bandwidth, 'bandwidth', positive=True)
    recording_weight = _v2._nonnegative(recording_weight, 'recording_weight')
    gate_regularization = _v2._nonnegative(gate_regularization, 'gate_regularization')
    _v2._require((support_features is None) == (query_features is None),
                 'Supply both support and query features, or neither')
    sf = qf = None
    if support_features is not None:
        sf = _v2._matrix(support_features, 'support_features')
        qf = _v2._matrix(query_features, 'query_features', sf.shape[1])
        _v2._require(len(sf) == len(support) and len(qf) == len(query),
                     'Feature and prediction rows differ')
    records, identities = _recordings(recording_ids, len(support))
    person, cross, transform = _v2._person_kernels(
        support, query, sf, qf, method=method, bandwidth=bandwidth,
        feature_config=feature_config, screen_center=screen_center, screen_scale=screen_scale)
    residual = _v2._finite(target - support, 'Support residual')
    kernel = _recording_kernel(person, records, recording_weight)
    corrections, solver = _v2._solve_path(kernel, residual, cross, regularizations)
    gate_weights = {alpha: 1.0 for alpha in regularizations}
    gate_metadata = None
    coverage = np.ones(len(query), dtype=np.float64)
    if method == 'gated_recording_rbf':
        gate_weights, gate_metadata = _gate_weights(
            support, residual, sf, records, identities, regularizations, bandwidth,
            recording_weight, feature_config, gate_regularization, screen_center, screen_scale)
        coverage = np.max(cross, axis=1)
    predictions = {
        alpha: _v2._finite(query + gate_weights[alpha] * coverage[:, None] * corrections[alpha],
                            'Calibrated B+ v3 prediction')
        for alpha in regularizations
    }
    return {'predictions': predictions, 'metadata': {
        'method': method, 'alphas': regularizations, 'bandwidth': bandwidth,
        'recording_weight': recording_weight,
        'support_recording_ids': identities, 'support_recording_count': len(identities),
        'transform': transform, 'solver': solver,
        'gate_weights': gate_weights, 'gate': gate_metadata,
        'kernel': 'RBF_person_plus_recording_component',
        'query_cross_kernel': 'person_only',
        'unseen_recording_cross_kernel': 'person_only',
        'query_recordings_may_be_seen': True,
        'recording_specific_query_component_used': False,
        'cross_kernel_policy': 'preserve_v2_person_only_transfer_even_when_recordings_overlap',
        'output_units': 'original_screen_pixels', 'backbone_updated': False,
        'query_labels_used': False, 'query_batch_statistics_fitted': False,
        'zero_residual_means_unchanged_base': True,
    }}
