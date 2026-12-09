"""Manual, restartable validation ensembles and frozen A/B final evaluation.

There is no training, optimizer, calibration, fitted ensemble weight, download,
or work on import. Existing experiment artifacts are never changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
import os
import platform
import re
import sys
import time

from .research_ensemble_common import (
    ROOT, CONFIG, OUTPUT, canonical_hash, digest, freeze_json, now, project_path,
    read_json, require, snapshot, source_hashes, verify_sources, write_json,
)


def prepare():
    """Freeze models, preprocessing, candidates and references before predictions."""
    from .research_ensemble_models import discover_neural_members
    from .research_ensemble_references import discover_reference_members, discover_mean_baseline
    from .research_ensemble_scoring import candidate_specs, FAMILY_EXPERIMENTS, SEEDS
    path = OUTPUT / 'prepared.json'
    if path.exists():
        result = read_json(path)
        verify_sources(result)
        require(result['candidate_specs'] == candidate_specs(), 'Ensemble definitions changed')
        return result
    require(not (OUTPUT / 'test_release.json').exists(), 'Cannot recreate preparation after test release')
    config = read_json(CONFIG)
    require(config['schema_version'] == 1 and config['seeds'] == list(SEEDS)
            and config['families'] == FAMILY_EXPERIMENTS
            and config['output_root'] == OUTPUT.relative_to(ROOT).as_posix(), 'Invalid closure contract')
    neural = discover_neural_members()
    references = discover_reference_members()
    baseline = discover_mean_baseline()
    require(len(neural) == 30 and len(references) == 75, 'Incomplete full-development reference roster')
    members = neural + references
    require(len({m['member_id'] for m in members}) == 105, 'Duplicate/incomplete member IDs')
    for family, experiment in FAMILY_EXPERIMENTS.items():
        selected = [m for m in members if m.get('family') == family]
        require(len(selected) == 5 and sorted(m['seed'] for m in selected) == list(SEEDS)
                and all(m['experiment'] == experiment for m in selected), 'Core family is incomplete')
    require(len(candidate_specs()) == 15, 'Expected fifteen fixed ensembles')
    source_prepared = project_path(config['source_prepared'])
    parent = read_json(source_prepared)
    data = parent['data']
    result = {
        'schema_version': 1, 'protocol_id': config['protocol_id'], 'status': 'prepared_before_inference',
        'created_at_utc': now(), 'config': config, 'source_sha256': source_hashes(),
        'source_prepared_sha256': digest(source_prepared), 'data': data,
        'candidate_specs': candidate_specs(), 'members': members, 'mean_baseline': baseline,
        'test_arrays_accessed': False, 'test_evaluated': False,
        'calibration_stage': 'B+', 'calibration_started': False,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    snapshot(result)
    freeze_json(path, result)
    print('PREPARED: 15 ensembles; 105 existing model references; fixed training-mean baseline.', flush=True)
    return result


def _record_paths(split, member):
    identity = member['member_id']
    require(re.fullmatch(r'[A-Za-z0-9_./-]+', identity) and '..' not in identity,
            'Unsafe prediction member ID')
    stem = identity.replace('/', '__')
    directory = OUTPUT / 'predictions' / split
    return directory / (stem + '.npz'), directory / (stem + '.json')


def _targets(member, aligned):
    # Classical estimators and train-mean baseline historically used float64 XY;
    # all neural training/evaluation used float32 XY. Preserve both exactly.
    if member.get('target_dtype', 'float32') == 'float64':
        return aligned['targets_xy_float64']
    return aligned['targets_xy']


def _parity(metrics, expected, config, member_id):
    require(isinstance(expected, dict), f'Missing historical validation metrics: {member_id}')
    tolerance = config['replay_tolerance']
    require(math.isclose(metrics['mse_px2'], expected['mse_px2'],
                         rel_tol=tolerance['mse_relative'], abs_tol=tolerance['mse_absolute_px2']),
            f'Validation MSE replay differs for {member_id}: {metrics["mse_px2"]} vs {expected["mse_px2"]}. '
            'Stop before test; inspect checkpoint, precision, transform and row alignment.')
    for key in ('coordinate_rmse_mm', 'radial_rmse_mm', 'mean_euclidean_mm'):
        require(abs(metrics[key] - expected[key]) <= tolerance['metric_absolute_mm'],
                f'Validation metric replay differs: {member_id}/{key}')
    if 'per_subject' in expected:
        require(set(metrics['per_subject']) == set(expected['per_subject']), 'Validation subjects changed')
        for subject, row in expected['per_subject'].items():
            require(metrics['per_subject'][subject]['sample_count'] == row['sample_count'],
                    'Validation subject sample count changed')
            for key in ('coordinate_rmse_mm', 'mean_euclidean_mm'):
                require(abs(metrics['per_subject'][subject][key] - row[key]) <=
                        tolerance['metric_absolute_mm'], f'Subject validation replay differs: {member_id}/{subject}')


def _verify_cached(split, member, prepared, aligned):
    import numpy as np
    from .research_ensemble_data import alignment_hash
    from .research_ensemble_scoring import score_prediction
    array_path, record_path = _record_paths(split, member)
    if not record_path.exists():
        return None
    _verify_one_member(member)
    record = read_json(record_path)
    require(record['status'] == 'completed' and record['split'] == split
            and record['member_sha256'] == canonical_hash(member)
            and record['prepared_sha256'] == digest(OUTPUT / 'prepared.json')
            and record['alignment_sha256'] == alignment_hash(aligned), 'Cached prediction binding differs')
    require(array_path.is_file() and digest(array_path) == record['prediction_sha256'],
            f'Cached prediction file changed: {array_path}')
    with np.load(array_path, allow_pickle=False) as stored:
        require(set(stored.files) == set(aligned) | {'predicted_xy'}, 'Unexpected prediction payload')
        for key, value in aligned.items():
            require(stored[key].dtype == value.dtype and np.array_equal(stored[key], value),
                    f'Cached prediction row/target/subject alignment differs: {key}')
        prediction = np.array(stored['predicted_xy'], copy=True)
    metrics = score_prediction(prediction, _targets(member, aligned), aligned['subject_ids'].tolist())
    require(metrics == record['metrics'], 'Cached prediction metrics changed')
    if split == 'validation':
        _parity(metrics, member['expected_validation_metrics'], prepared['config'], member['member_id'])
    return prediction, record


def _environment():
    import numpy as np
    import torch
    require(torch.cuda.is_available(), 'CUDA is required for the registered neural replay; no CPU fallback')
    return {'python': platform.python_version(), 'numpy': str(np.__version__),
            'torch': str(torch.__version__), 'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(), 'gpu': torch.cuda.get_device_name(0)}


def _cool_before(split, member, seconds):
    state_path = OUTPUT / 'queue_state.json'
    state = read_json(state_path) if state_path.exists() else {}
    group = member['kind'] + '/' + member['experiment']
    previous = state.get('last_completed_group')
    finished = state.get('last_finished_at_utc')
    if seconds > 0 and previous and previous != group and finished:
        until = datetime.fromisoformat(finished).timestamp() + seconds
        remaining = max(0.0, until - time.time())
        if remaining:
            print(f'COOLING between model families: {math.ceil(remaining)} seconds remain.', flush=True)
        while True:
            remaining = until - time.time()
            if remaining <= 0:
                break
            time.sleep(min(1.0, remaining))
    state.update({'status': 'running', 'phase': split, 'active_member_id': member['member_id'],
                  'active_group': group, 'started_at_utc': now(), 'cooling_seconds': seconds})
    write_json(state_path, state)


def _complete_job(split, member):
    state = read_json(OUTPUT / 'queue_state.json')
    state.update({'status': 'idle', 'phase': split, 'active_member_id': None,
                  'last_completed_group': member['kind'] + '/' + member['experiment'],
                  'last_finished_at_utc': now()})
    write_json(OUTPUT / 'queue_state.json', state)


def _export_member(split, member, dataset, prepared, aligned, cooling_seconds, environment):
    import numpy as np
    from .research_ensemble_data import alignment_hash
    from .research_ensemble_models import predict_member
    from .research_ensemble_references import predict_reference
    from .research_ensemble_scoring import score_prediction
    cached = _verify_cached(split, member, prepared, aligned)
    if cached is not None:
        state_path = OUTPUT / 'queue_state.json'
        if state_path.exists():
            state = read_json(state_path)
            if state.get('active_member_id') == member['member_id'] and state.get('phase') == split:
                state.update({'status': 'idle', 'active_member_id': None,
                              'last_completed_group': member['kind'] + '/' + member['experiment'],
                              'last_finished_at_utc': cached[1]['completed_at_utc']})
                write_json(state_path, state)
        print(f'SKIP verified {split}: {member["member_id"]}', flush=True)
        return cached
    require(not (split == 'validation' and (OUTPUT / 'test_release.json').exists()),
            'Cannot generate new development predictions after test release')
    verify_sources(prepared)
    _cool_before(split, member, cooling_seconds)
    started = time.perf_counter()
    print(f'PREDICT {split}: {member["member_id"]}', flush=True)
    predictor = predict_member if member['kind'] in ('route1', 'route4', 'part_b') else predict_reference
    prediction = predictor(member, dataset, device='cuda')
    metrics = score_prediction(prediction, _targets(member, aligned), aligned['subject_ids'].tolist())
    if split == 'validation':
        _parity(metrics, member['expected_validation_metrics'], prepared['config'], member['member_id'])
    verify_sources(prepared)
    array_path, record_path = _record_paths(split, member)
    array_path.parent.mkdir(parents=True, exist_ok=True)
    # A crash between payload and metadata is recoverable. Preserve its unbound
    # payload instead of treating it as a completed prediction or deleting it.
    if array_path.exists() and not record_path.exists():
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        orphan = array_path.with_name(array_path.stem + '.incomplete_' + stamp + '.npz')
        require(array_path.resolve().is_relative_to(OUTPUT.resolve())
                and orphan.resolve().is_relative_to(OUTPUT.resolve()), 'Unsafe recovery path')
        array_path.rename(orphan)
    temporary = array_path.with_name(array_path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, predicted_xy=prediction, **aligned)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, array_path)
    record = {
        'schema_version': 1, 'status': 'completed', 'split': split,
        'member_id': member['member_id'], 'member_sha256': canonical_hash(member),
        'prepared_sha256': digest(OUTPUT / 'prepared.json'),
        'alignment_sha256': alignment_hash(aligned), 'prediction_sha256': digest(array_path),
        'metrics': metrics, 'target_dtype': str(_targets(member, aligned).dtype),
        'environment': environment, 'elapsed_seconds': time.perf_counter() - started,
        'completed_at_utc': now(), 'test_arrays_accessed': split == 'test', 'test_evaluated': split == 'test',
        'training_performed': False, 'calibration_performed': False,
    }
    freeze_json(record_path, record)
    _complete_job(split, member)
    print(f'  RMSE={metrics["coordinate_rmse_mm"]:.4f} mm; MEE={metrics["mean_euclidean_mm"]:.4f} mm', flush=True)
    return prediction, record


def _collect(prepared, split, *, cooling_seconds, release=None, core_only=False):
    from .research_ensemble_data import open_evaluation_split, alignment_payload, alignment_hash
    from .research_ensemble_references import feature_alignment_evidence
    dataset = open_evaluation_split(prepared, split, release=release)
    try:
        aligned = alignment_payload(dataset)
        environment = _environment()
        env_path = OUTPUT / (split + '_environment.json')
        freeze_json(env_path, environment)
        member_predictions = {family: {} for family in ('N', 'T', 'S', 'P')}
        records, hashes = {}, {}
        # All raw reference checkpoints are replayed on development before test
        # release, so loader/precision failures cannot first be debugged on test.
        roster = ([m for m in prepared['members'] if m.get('family')]
                  if core_only else prepared['members'] + [prepared['mean_baseline']])
        for member in roster:
            predicted, record = _export_member(split, member, dataset, prepared, aligned,
                                               cooling_seconds, environment)
            records[member['member_id']] = record
            _, record_path = _record_paths(split, member)
            hashes[record_path.relative_to(OUTPUT).as_posix()] = digest(record_path)
            family = member.get('family')
            if family:
                member_predictions[family][member['seed']] = predicted
        alignment_proof = None if core_only else feature_alignment_evidence(dataset)
        return {'aligned': aligned, 'alignment_sha256': alignment_hash(aligned),
                'member_predictions': member_predictions, 'records': records,
                'prediction_record_sha256': hashes, 'feature_alignment': alignment_proof,
                'environment': environment}
    finally:
        dataset.close()


def _reference_summary(prepared, records):
    import numpy as np
    from .research_ensemble_scoring import METRIC_KEYS
    groups = {}
    for member in prepared['members']:
        key = member['kind'] + '/' + member['experiment']
        groups.setdefault(key, []).append(member)
    result = {}
    for key, members in groups.items():
        members.sort(key=lambda row: row['seed'])
        require([row['seed'] for row in members] == prepared['config']['seeds'], 'Reference family incomplete')
        metrics = [records[row['member_id']]['metrics'] for row in members]
        result[key] = {
            'seeds': [row['seed'] for row in members],
            'checkpoint_policy': prepared['config']['checkpoint_policy'][members[0]['kind']],
            'interpretation': 'Mean and population SD of five individual scores; NOT a prediction ensemble.',
            'metrics': {name: {'mean': float(np.mean([m[name] for m in metrics])),
                               'population_sd': float(np.std([m[name] for m in metrics], ddof=0)),
                               'n': 5, 'ddof': 0} for name in METRIC_KEYS},
            'macro_subject': {name: {'mean': float(np.mean([m['macro_subject'][name] for m in metrics])),
                                     'population_sd': float(np.std([m['macro_subject'][name] for m in metrics], ddof=0))}
                              for name in METRIC_KEYS},
        }
    return result


def _verify_evidence_files(summary):
    for relative, expected in summary['prediction_record_sha256'].items():
        path = (OUTPUT / relative).resolve()
        require(path.is_relative_to(OUTPUT.resolve()) and digest(path) == expected,
                'Frozen prediction record changed')
        record = read_json(path)
        require(digest(path.with_suffix('.npz')) == record['prediction_sha256'],
                'Frozen prediction array changed')


def _verify_one_member(member):
    from .research_ensemble_models import verify_member
    from .research_ensemble_references import verify_reference_member
    if member['kind'] in ('route1', 'route4', 'part_b'):
        verify_member(member)
    else:
        verify_reference_member(member)


def _recompute_ensemble_evidence(prepared, summary):
    """Recompute cached scores/ranking from hash-bound arrays; no model calls."""
    import numpy as np
    from .research_ensemble_scoring import score_ensembles
    _verify_evidence_files(summary)
    members = {family: {} for family in ('N', 'T', 'S', 'P')}
    aligned = None
    for member in prepared['members']:
        family = member.get('family')
        if not family:
            continue
        _verify_one_member(member)
        array_path, record_path = _record_paths('validation', member)
        require(record_path.relative_to(OUTPUT).as_posix() in summary['prediction_record_sha256'],
                'Core prediction omitted from validation evidence')
        record = read_json(record_path)
        require(record['member_sha256'] == canonical_hash(member)
                and record['prepared_sha256'] == digest(OUTPUT / 'prepared.json'), 'Core cache binding differs')
        with np.load(array_path, allow_pickle=False) as stored:
            local = {name: np.array(stored[name], copy=True) for name in
                     ('source_indices', 'subject_ids', 'targets_xy', 'targets_xy_float64')}
            if aligned is None:
                aligned = local
            else:
                require(all(local[k].dtype == aligned[k].dtype and np.array_equal(local[k], aligned[k])
                            for k in local), 'Ensemble cached row/subject/target alignment differs')
            members[family][member['seed']] = np.array(stored['predicted_xy'], copy=True)
        from .research_ensemble_data import alignment_hash
        require(alignment_hash(local) == summary['alignment_sha256'] == record['alignment_sha256'],
                'Validation alignment binding differs')
    result = score_ensembles(members, aligned['targets_xy'], aligned['subject_ids'].tolist())
    require(result == summary['ensembles'], 'Cached ensemble scores/ranking differ from prediction evidence')
    return result


def ensemble_validation(prepared, *, cooling_seconds):
    """Current user-authorized phase: twenty weights, fifteen ensembles, no test."""
    from .research_ensemble_scoring import score_ensembles
    verify_sources(prepared)
    require(not (OUTPUT / 'test_release.json').exists(), 'Ensemble development is closed after test release')
    path = OUTPUT / 'ensemble_validation_summary.json'
    if path.exists():
        summary = read_json(path)
        require(summary['prepared_sha256'] == digest(OUTPUT / 'prepared.json'), 'Cached preparation changed')
        scores = _recompute_ensemble_evidence(prepared, summary)
    else:
        collected = _collect(prepared, 'validation', cooling_seconds=cooling_seconds, core_only=True)
        scores = score_ensembles(collected['member_predictions'], collected['aligned']['targets_xy'],
                                 collected['aligned']['subject_ids'].tolist())
        verify_sources(prepared)
        for member in prepared['members']:
            if member.get('family'):
                _verify_one_member(member)
        summary = {
            'schema_version': 1, 'status': 'completed_ensemble_validation',
            'protocol_id': prepared['protocol_id'], 'prepared_sha256': digest(OUTPUT / 'prepared.json'),
            'sample_count': len(collected['aligned']['source_indices']),
            'alignment_sha256': collected['alignment_sha256'], 'environment': collected['environment'],
            'ensembles': scores, 'prediction_record_sha256': collected['prediction_record_sha256'],
            'validation_parity_passed_for_core_members': True,
            'all_A_B_reference_replay_completed': False,
            'test_arrays_accessed': False, 'test_evaluated': False, 'test_access': 'prohibited_by_user',
        }
        freeze_json(path, summary)
    freeze_json(OUTPUT / 'ensemble_selection.json', {
        'schema_version': 1, 'status': 'ensemble_selected_on_validation_only',
        'protocol_id': prepared['protocol_id'], 'prepared_sha256': digest(OUTPUT / 'prepared.json'),
        'ensemble_validation_summary_sha256': digest(path),
        'winner_candidate_id': scores['winner_candidate_id'],
        'winner_spec': scores['candidates'][scores['winner_candidate_id']]['spec'],
        'test_access': 'prohibited_by_user', 'A_and_B_closed': False, 'calibration_stage': 'B+',
    })
    for identity in scores['ranking']:
        metric = scores['candidates'][identity]['metrics']
        print(f'{identity:12s} RMSE={metric["coordinate_rmse_mm"]:.4f} MEE={metric["mean_euclidean_mm"]:.4f}', flush=True)
    state_path = OUTPUT / 'queue_state.json'
    state = read_json(state_path) if state_path.exists() else {}
    state.update({'status': 'finished_validation_only', 'phase': 'ensembles', 'finished_at_utc': now(),
                  'test_access': 'prohibited_by_user', 'test_evaluated': False})
    write_json(state_path, state)
    print('ENSEMBLE VALIDATION COMPLETE. Test remains sealed; A/B are not yet finally closed.', flush=True)
    return summary


def validation(prepared, *, cooling_seconds):
    from .research_ensemble_scoring import score_ensembles
    verify_sources(prepared)
    _verify_all_members(prepared)
    path = OUTPUT / 'validation_summary.json'
    if path.exists():
        summary = read_json(path)
        require(summary['prepared_sha256'] == digest(OUTPUT / 'prepared.json'), 'Validation preparation changed')
        _verify_evidence_files(summary)
        _recompute_ensemble_evidence(prepared, summary)
        return summary
    require(not (OUTPUT / 'test_release.json').exists(), 'Development is closed after test release')
    collected = _collect(prepared, 'validation', cooling_seconds=cooling_seconds)
    scores = score_ensembles(collected['member_predictions'], collected['aligned']['targets_xy'],
                             collected['aligned']['subject_ids'].tolist())
    summary = {
        'schema_version': 1, 'status': 'completed_validation', 'protocol_id': prepared['protocol_id'],
        'prepared_sha256': digest(OUTPUT / 'prepared.json'),
        'sample_count': len(collected['aligned']['source_indices']),
        'alignment_sha256': collected['alignment_sha256'], 'environment': collected['environment'],
        'ensembles': scores, 'references': _reference_summary(prepared, collected['records']),
        'mean_baseline': collected['records'][prepared['mean_baseline']['member_id']]['metrics'],
        'prediction_record_sha256': collected['prediction_record_sha256'],
        'classical_feature_alignment': collected['feature_alignment'],
        'validation_parity_passed_for_all_members': True,
        'test_arrays_accessed': False, 'test_evaluated': False,
        'interpretation': 'Development ranking on four held-out subjects; seed SD is not a subject-population CI.',
    }
    verify_sources(prepared)
    _verify_all_members(prepared)
    freeze_json(path, summary)
    for identity in scores['ranking']:
        metric = scores['candidates'][identity]['metrics']
        print(f'{identity:12s} RMSE={metric["coordinate_rmse_mm"]:.4f} MEE={metric["mean_euclidean_mm"]:.4f}', flush=True)
    return summary


def freeze_selection(prepared, summary):
    from .research_ensemble_scoring import candidate_specs
    verify_sources(prepared)
    _verify_all_members(prepared)
    _recompute_ensemble_evidence(prepared, summary)
    require(summary['validation_parity_passed_for_all_members'] is True, 'Validation replay has not passed')
    winner = summary['ensembles']['winner_candidate_id']
    specs = {spec['candidate_id']: spec for spec in candidate_specs()}
    family_ids = [spec['candidate_id'] for spec in candidate_specs() if spec['family_count'] == 1]
    result = {
        'schema_version': 1, 'status': 'frozen_before_test', 'protocol_id': prepared['protocol_id'],
        'prepared_sha256': digest(OUTPUT / 'prepared.json'),
        'validation_summary_sha256': digest(OUTPUT / 'validation_summary.json'),
        'winner_candidate_id': winner, 'winner_spec': specs[winner],
        'test_ensemble_ids': list(dict.fromkeys([winner, *family_ids])),
        'test_reference_member_ids': [m['member_id'] for m in prepared['members']],
        'test_mean_baseline_id': prepared['mean_baseline']['member_id'],
        'rule': prepared['config']['ranking'], 'test_for_selection': False,
        'test_arrays_accessed': False, 'test_evaluated': False,
        'calibration_stage': 'B+', 'calibration_started': False,
    }
    freeze_json(OUTPUT / 'selection.json', result)
    print(f'FROZEN validation winner: {winner}. Test has not been opened by this step.', flush=True)
    return result


def _verify_all_members(prepared):
    for member in prepared['members'] + [prepared['mean_baseline']]:
        _verify_one_member(member)


def final_test(prepared, selection, *, cooling_seconds, open_test):
    require(prepared['config'].get('test_execution_enabled') is True,
            'TEST ACCESS DENIED by the latest user instruction; a future authorized version is required')
    require(open_test is True, 'Use --open-test with --phase test/all for the authorized final evaluation')
    from .research_ensemble_scoring import candidate_specs, combine_predictions, score_prediction
    verify_sources(prepared)
    require(read_json(OUTPUT / 'selection.json') == selection, 'Selection changed')
    summary = read_json(OUTPUT / 'validation_summary.json')
    require(digest(OUTPUT / 'validation_summary.json') == selection['validation_summary_sha256'],
            'Validation summary changed after freeze')
    _verify_evidence_files(summary)
    require(freeze_selection(prepared, summary) == selection, 'Test selection is not the validation-derived rule')
    _verify_all_members(prepared)
    release_path = OUTPUT / 'test_release.json'
    if release_path.exists():
        release = read_json(release_path)
        require(release['selection_sha256'] == digest(OUTPUT / 'selection.json')
                and release['prepared_sha256'] == digest(OUTPUT / 'prepared.json'), 'Test release binding changed')
    else:
        release = {'schema_version': 1, 'authorization': 'explicit_manual_test_release',
                   'released_at_utc': now(), 'prepared_sha256': digest(OUTPUT / 'prepared.json'),
                   'selection_sha256': digest(OUTPUT / 'selection.json'),
                   'selection_rule_locked': True, 'calibration_started': False}
        freeze_json(release_path, release)
    completed = OUTPUT / 'test_summary.json'
    if completed.exists():
        result = read_json(completed)
        require(result['selection_sha256'] == digest(OUTPUT / 'selection.json'), 'Completed test selection changed')
        _verify_evidence_files(result)
    else:
        collected = _collect(prepared, 'test', cooling_seconds=cooling_seconds, release=release)
        registry = {spec['candidate_id']: spec for spec in candidate_specs()}
        ensemble_results = {}
        for identity in selection['test_ensemble_ids']:
            predicted = combine_predictions(registry[identity], collected['member_predictions'])
            metrics = score_prediction(predicted, collected['aligned']['targets_xy'],
                                       collected['aligned']['subject_ids'].tolist())
            ensemble_results[identity] = {'spec': registry[identity], 'metrics': metrics,
                                         'role': 'validation_selected' if identity == selection['winner_candidate_id']
                                                 else 'predeclared_family_reference'}
        result = {
            'schema_version': 1, 'status': 'completed_frozen_test', 'protocol_id': prepared['protocol_id'],
            'prepared_sha256': digest(OUTPUT / 'prepared.json'), 'selection_sha256': digest(OUTPUT / 'selection.json'),
            'release_sha256': digest(release_path), 'sample_count': len(collected['aligned']['source_indices']),
            'alignment_sha256': collected['alignment_sha256'], 'environment': collected['environment'],
            'validation_selected_ensemble': selection['winner_candidate_id'],
            'ensembles': ensemble_results, 'references': _reference_summary(prepared, collected['records']),
            'mean_baseline': collected['records'][prepared['mean_baseline']['member_id']]['metrics'],
            'prediction_record_sha256': collected['prediction_record_sha256'],
            'classical_feature_alignment': collected['feature_alignment'],
            'test_arrays_accessed': True, 'test_evaluated': True, 'test_used_for_selection': False,
            'training_performed': False, 'calibration_performed': False,
            'interpretation': 'One frozen evaluation, resumable per predictor; no test ranking or post-test tuning.',
        }
        verify_sources(prepared)
        _verify_all_members(prepared)
        freeze_json(completed, result)
    freeze_json(OUTPUT / 'closure.json', {
        'schema_version': 1, 'status': 'A_and_B_closed', 'protocol_id': prepared['protocol_id'],
        'prepared_sha256': digest(OUTPUT / 'prepared.json'), 'selection_sha256': digest(OUTPUT / 'selection.json'),
        'test_summary_sha256': digest(completed), 'calibration_stage': 'B+', 'calibration_started': False,
        'future_test_disclosure': prepared['config']['future_B_plus'],
    })
    state_path = OUTPUT / 'queue_state.json'
    state = read_json(state_path) if state_path.exists() else {}
    state.update({'status': 'finished', 'phase': 'A_and_B_closed', 'finished_at_utc': now()})
    write_json(state_path, state)
    winner = selection['winner_candidate_id']
    metric = result['ensembles'][winner]['metrics']
    print(f'A/B CLOSED. Frozen winner {winner}: TEST RMSE={metric["coordinate_rmse_mm"]:.4f} mm; '
          f'MEE={metric["mean_euclidean_mm"]:.4f} mm. Calibration remains B+.', flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manual-run', action='store_true', help='Required explicit manual invocation')
    parser.add_argument('--phase', choices=('prepare', 'ensembles', 'validation', 'freeze', 'test', 'all'), default='ensembles')
    parser.add_argument('--open-test', action='store_true', help='Allow final test ONLY after frozen validation selection')
    parser.add_argument('--cooling-seconds', type=int, default=480, help='Rest between model families; default 8 minutes')
    args = parser.parse_args(argv)
    require(args.manual_run, 'This workflow only runs with --manual-run')
    require(args.cooling_seconds >= 0, 'Cooling interval cannot be negative')
    require(not args.open_test or args.phase in ('test', 'all'), '--open-test is only valid with --phase test/all')
    require(args.phase != 'test' or args.open_test, '--phase test requires --open-test')
    require(args.phase != 'all' or args.open_test, '--phase all includes test and requires --open-test')
    if args.phase in ('test', 'all'):
        require(read_json(CONFIG).get('test_execution_enabled') is True,
                'TEST ACCESS DENIED by the latest user instruction. Run --phase ensembles only.')
    # Use the existing shared OS-held lock; stale PID files cannot admit two jobs.
    from .research_routes_common import exclusive_run
    with exclusive_run():
        try:
            prepared = prepare()
            verify_sources(prepared)
            if args.phase == 'prepare':
                return
            if args.phase == 'ensembles':
                ensemble_validation(prepared, cooling_seconds=args.cooling_seconds)
                return
            if args.phase == 'test':
                require((OUTPUT / 'selection.json').is_file(), 'Run validation/freeze before the test phase')
                selection = read_json(OUTPUT / 'selection.json')
            else:
                summary = validation(prepared, cooling_seconds=args.cooling_seconds)
                selection = freeze_selection(prepared, summary)
                if args.phase in ('validation', 'freeze'):
                    return
            final_test(prepared, selection, cooling_seconds=args.cooling_seconds, open_test=args.open_test)
        except BaseException as exc:
            if OUTPUT.exists():
                state_path = OUTPUT / 'queue_state.json'
                state = read_json(state_path) if state_path.exists() else {}
                state.update({'status': 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                              'stopped_at_utc': now(), 'error_type': type(exc).__name__, 'error': str(exc)})
                write_json(state_path, state)
            raise


if __name__ == '__main__':
    main(sys.argv[1:])
