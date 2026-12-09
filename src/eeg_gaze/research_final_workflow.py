"""Frozen 28-row A/B evaluation with five metric families and no fitting."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
import time

from .research_final_common import (
    ROOT, CONFIG, OUTPUT, PRIOR, PROTOCOL_ID, ENSEMBLE_IDS, canonical_hash,
    digest, freeze_json, now, project_path, read_json, require, report_roster,
    snapshot, source_hashes, verify_sources, write_json,
)
from .research_ensemble_workflow import _targets, _parity, _environment, _verify_one_member


def prepare():
    path = OUTPUT / 'prepared.json'
    if path.exists():
        result = read_json(path)
        verify_sources(result)
        require(result['report_roster'] == report_roster(result), 'Frozen report roster changed')
        return result
    from .research_ensemble_common import verify_sources as verify_prior_sources
    from .research_ensemble_scoring import candidate_specs
    config = read_json(CONFIG)
    require(config['protocol_id'] == PROTOCOL_ID and config['test_execution_enabled'] is True
            and config['default_cooling_seconds'] == 0
            and config['test_ensemble_ids'] == list(ENSEMBLE_IDS)
            and config['hit_rate_thresholds_mm'] == [25, 50, 100], 'Invalid final evaluation contract')
    old = read_json(PRIOR / 'prepared.json')
    verify_prior_sources(old)
    selected = read_json(PRIOR / 'ensemble_selection.json')
    old_summary = read_json(PRIOR / 'ensemble_validation_summary.json')
    require(selected['prepared_sha256'] == digest(PRIOR / 'prepared.json')
            and selected['ensemble_validation_summary_sha256'] == digest(PRIOR / 'ensemble_validation_summary.json')
            and old_summary['prepared_sha256'] == selected['prepared_sha256']
            and old_summary['validation_parity_passed_for_core_members'] is True
            and old_summary['test_evaluated'] is False
            and selected['winner_candidate_id'] == config['validation_selected_ensemble'] == 'e12_NTP'
            and old_summary['ensembles']['winner_candidate_id'] == 'e12_NTP',
            'Prior validation selection/evidence differs')
    require(len(old['members']) == len({m['member_id'] for m in old['members']}) == 105,
            'Need all105 frozen members')
    registry = {row['candidate_id']: row for row in candidate_specs()}
    result = {
        'schema_version': 2, 'protocol_id': PROTOCOL_ID, 'status': 'prepared_before_final_test',
        'created_at_utc': now(), 'config': config, 'source_sha256': source_hashes(),
        'prior_evidence_sha256': {(PRIOR / name).relative_to(ROOT).as_posix(): digest(PRIOR / name)
                                 for name in ('prepared.json', 'ensemble_validation_summary.json', 'ensemble_selection.json')},
        'data': old['data'], 'members': old['members'], 'mean_baseline': old['mean_baseline'],
        'candidate_specs': [registry[name] for name in ENSEMBLE_IDS],
        'test_arrays_accessed': False, 'test_evaluated': False,
        'calibration_stage': 'B+', 'calibration_started': False,
    }
    result['report_roster'] = report_roster(result)
    require(len(result['report_roster']) == 28, 'Need exactly28 report rows')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    snapshot(result)
    freeze_json(path, result)
    print('FROZEN:28 report rows;105 existing checkpoints plus fixed training mean;6 ensembles;5 metric families;cooling=0.', flush=True)
    return result


def _record_paths(split, member):
    require(split in ('validation', 'test'), 'Invalid evaluation split')
    identity = member['member_id']
    require(re.fullmatch(r'[A-Za-z0-9_./-]+', identity) and '..' not in identity, 'Unsafe member ID')
    stem = identity.replace('/', '__')
    directory = OUTPUT / 'predictions' / split
    return directory / (stem + '.npz'), directory / (stem + '.json')


def _score(prediction, member, aligned, prepared):
    from .research_final_metrics import score_final_prediction
    return score_final_prediction(prediction, _targets(member, aligned), aligned['subject_ids'].tolist(),
                                  pixels_per_mm=prepared['config']['pixels_per_mm'],
                                  geometry=prepared['config']['geometry'])


def _read_prediction(array_path, aligned):
    import numpy as np
    with np.load(array_path, allow_pickle=False) as saved:
        require(set(saved.files) == set(aligned) | {'predicted_xy'}, 'Unexpected prediction payload')
        for name, value in aligned.items():
            require(saved[name].dtype == value.dtype and np.array_equal(saved[name], value),
                    'Prediction row/target/subject alignment differs: ' + name)
        return np.array(saved['predicted_xy'], copy=True)


def _verify_cached(split, member, prepared, aligned):
    from .research_final_data import alignment_hash
    array_path, record_path = _record_paths(split, member)
    if not record_path.exists():
        return None
    record = read_json(record_path)
    require(record['status'] == 'completed' and record['split'] == split
            and record['member_id'] == member['member_id']
            and record['member_sha256'] == canonical_hash(member)
            and record['prepared_sha256'] == digest(OUTPUT / 'prepared.json')
            and record['alignment_sha256'] == alignment_hash(aligned)
            and digest(array_path) == record['prediction_sha256'], 'Completed prediction binding differs')
    prediction = _read_prediction(array_path, aligned)
    metrics = _score(prediction, member, aligned, prepared)
    require(metrics == record['metrics'], 'Completed prediction metrics differ')
    if split == 'validation':
        _parity(metrics, member['expected_validation_metrics'], prepared['config'], member['member_id'])
    return prediction, record


def _import_core_validation(member, prepared, aligned):
    """Only hash-bound old validation arrays; never an old test prediction."""
    if member.get('family') is None:
        return None
    from .research_ensemble_data import alignment_hash
    from .research_ensemble_scoring import score_prediction
    stem = member['member_id'].replace('/', '__')
    record_path = PRIOR / 'predictions' / 'validation' / (stem + '.json')
    array_path = record_path.with_suffix('.npz')
    old_summary = read_json(PRIOR / 'ensemble_validation_summary.json')
    record = read_json(record_path)
    require(old_summary['prediction_record_sha256'][record_path.relative_to(PRIOR).as_posix()] == digest(record_path)
            and record['status'] == 'completed' and record['split'] == 'validation'
            and record['member_id'] == member['member_id']
            and record['member_sha256'] == canonical_hash(member)
            and record['prepared_sha256'] == digest(PRIOR / 'prepared.json')
            and record['alignment_sha256'] == old_summary['alignment_sha256'] == alignment_hash(aligned)
            and record['test_arrays_accessed'] is False and record['test_evaluated'] is False
            and digest(array_path) == record['prediction_sha256'], 'Prior core validation cache differs')
    prediction = _read_prediction(array_path, aligned)
    old_metrics = score_prediction(prediction, _targets(member, aligned), aligned['subject_ids'].tolist())
    require(old_metrics == record['metrics'], 'Prior core validation metrics differ')
    _parity(old_metrics, member['expected_validation_metrics'], prepared['config'], member['member_id'])
    return prediction, {'record_path': record_path.relative_to(ROOT).as_posix(),
                        'record_sha256': digest(record_path), 'prediction_sha256': record['prediction_sha256'],
                        'prepared_sha256': record['prepared_sha256']}


def _state(**values):
    path = OUTPUT / 'queue_state.json'
    state = read_json(path) if path.exists() else {}
    state.update(values)
    write_json(path, state)


def _persist_prediction(array_path, prediction, aligned):
    import numpy as np
    array_path.parent.mkdir(parents=True, exist_ok=True)
    if array_path.exists():
        # A missing record means that this payload never became completed evidence.
        stamp = str(time.time_ns())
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


def _export_member(split, member, dataset, prepared, aligned, environment, number):
    from .research_final_data import alignment_hash
    from .research_ensemble_models import predict_member
    from .research_ensemble_references import predict_reference
    _state(status='running', phase=split, active_member_id=member['member_id'],
           active_number=number, total_members=106, cooling_seconds=0, started_member_at_utc=now())
    print(f'[{split} {number}/106] VERIFY {member["member_id"]}', flush=True)
    _verify_one_member(member)
    cached = _verify_cached(split, member, prepared, aligned)
    if cached is not None:
        print('  SKIP verified cached prediction', flush=True)
        _state(active_member_id=None, completed_members=number)
        return cached
    require(not (split == 'validation' and (OUTPUT / 'test_release.json').exists()),
            'Cannot generate new development predictions after test release')
    verify_sources(prepared)
    started = time.perf_counter()
    imported = _import_core_validation(member, prepared, aligned) if split == 'validation' else None
    if imported is not None:
        prediction, imported_from = imported
        print('  IMPORT verified prior validation prediction', flush=True)
    else:
        imported_from = None
        predictor = predict_member if member['kind'] in ('route1', 'route4', 'part_b') else predict_reference
        print('  PREDICT with frozen checkpoint', flush=True)
        prediction = predictor(member, dataset, device='cuda')
    metrics = _score(prediction, member, aligned, prepared)
    if split == 'validation':
        _parity(metrics, member['expected_validation_metrics'], prepared['config'], member['member_id'])
    verify_sources(prepared)
    array_path, record_path = _record_paths(split, member)
    _persist_prediction(array_path, prediction, aligned)
    record = {
        'schema_version': 2, 'status': 'completed', 'split': split, 'member_id': member['member_id'],
        'member_sha256': canonical_hash(member), 'prepared_sha256': digest(OUTPUT / 'prepared.json'),
        'alignment_sha256': alignment_hash(aligned), 'prediction_sha256': digest(array_path),
        'metrics': metrics, 'target_dtype': str(_targets(member, aligned).dtype),
        'environment': environment, 'elapsed_seconds': time.perf_counter() - started,
        'completed_at_utc': now(), 'imported_from': imported_from,
        'test_arrays_accessed': split == 'test', 'test_evaluated': split == 'test',
        'training_performed': False, 'calibration_performed': False,
    }
    freeze_json(record_path, record)
    _state(active_member_id=None, completed_members=number, last_finished_at_utc=now())
    print(f'  RMSE={metrics["coordinate_rmse_mm"]:.4f}mm MEE={metrics["mean_euclidean_mm"]:.4f}mm '
          f'R2={metrics["r2_percent"]:.3f}% Acc50={metrics["hit_rate_50mm_percent"]:.3f}%', flush=True)
    return prediction, record


def _collect(prepared, split, release=None):
    from .research_final_data import open_final_split, alignment_payload, alignment_hash, feature_alignment_evidence
    dataset = open_final_split(prepared, split, release=release)
    try:
        aligned = alignment_payload(dataset)
        proof = feature_alignment_evidence(dataset)
        environment = _environment()
        freeze_json(OUTPUT / (split + '_environment.json'), environment)
        member_predictions = {family: {} for family in ('N', 'T', 'S', 'P')}
        records, hashes = {}, {}
        for number, member in enumerate(prepared['members'] + [prepared['mean_baseline']], 1):
            prediction, record = _export_member(split, member, dataset, prepared, aligned, environment, number)
            records[member['member_id']] = record
            _, record_path = _record_paths(split, member)
            hashes[record_path.relative_to(OUTPUT).as_posix()] = digest(record_path)
            if member.get('family'):
                member_predictions[member['family']][member['seed']] = prediction
        return {'aligned': aligned, 'alignment_sha256': alignment_hash(aligned),
                'member_predictions': member_predictions, 'records': records,
                'prediction_record_sha256': hashes, 'classical_feature_alignment': proof,
                'environment': environment}
    finally:
        dataset.close()


def _reference_summary(prepared, records):
    from .research_final_metrics import summarize_seed_metrics
    groups = {}
    for member in prepared['members']:
        key = member['experiment']
        groups.setdefault(key, []).append(member)
    results = {}
    for key, members in groups.items():
        members.sort(key=lambda row: row['seed'])
        require([m['seed'] for m in members] == prepared['config']['seeds'], 'Incomplete five-seed family')
        results[key] = {
            'kind': members[0]['kind'], 'seeds': [m['seed'] for m in members],
            'checkpoint_policy': prepared['config']['checkpoint_policy'][members[0]['kind']],
            'interpretation': 'Mean and population SD of five separate seed scores, not a prediction ensemble.',
            'summary': summarize_seed_metrics([records[m['member_id']]['metrics'] for m in members]),
            'individual_members': {m['member_id']: records[m['member_id']]['metrics'] for m in members},
        }
    return results


def _verify_evidence_files(summary):
    require(len(summary['prediction_record_sha256']) == 106, 'Incomplete prediction evidence')
    for relative, expected in summary['prediction_record_sha256'].items():
        path = (OUTPUT / relative).resolve()
        require(path.is_relative_to(OUTPUT.resolve()) and digest(path) == expected, 'Prediction record changed')
        record = read_json(path)
        require(record['status'] == 'completed' and digest(path.with_suffix('.npz')) == record['prediction_sha256'],
                'Prediction payload changed')


def _build_summary(prepared, collected, split):
    from .research_ensemble_scoring import combine_predictions
    from .research_final_metrics import score_final_prediction
    ensembles = {}
    for spec in prepared['candidate_specs']:
        prediction = combine_predictions(spec, collected['member_predictions'])
        metrics = score_final_prediction(prediction, collected['aligned']['targets_xy'],
            collected['aligned']['subject_ids'].tolist(), pixels_per_mm=prepared['config']['pixels_per_mm'],
            geometry=prepared['config']['geometry'])
        ensembles[spec['candidate_id']] = {
            'spec': spec, 'metrics': metrics,
            'role': 'validation_selected' if spec['candidate_id'] == 'e12_NTP' else 'predeclared_comparison',
        }
    return {
        'schema_version': 2, 'status': 'completed_validation' if split == 'validation' else 'completed_frozen_test',
        'protocol_id': PROTOCOL_ID, 'prepared_sha256': digest(OUTPUT / 'prepared.json'),
        'sample_count': len(collected['aligned']['source_indices']),
        'subject_ids': sorted(set(collected['aligned']['subject_ids'].tolist())),
        'alignment_sha256': collected['alignment_sha256'], 'environment': collected['environment'],
        'report_roster': prepared['report_roster'], 'references': _reference_summary(prepared, collected['records']),
        'mean_baseline': collected['records'][prepared['mean_baseline']['member_id']]['metrics'],
        'ensembles': ensembles, 'validation_selected_ensemble': 'e12_NTP',
        'prediction_record_sha256': collected['prediction_record_sha256'],
        'classical_feature_alignment': collected['classical_feature_alignment'],
        'validation_parity_passed_for_all_members': True,
        'metric_contract': {key: prepared['config'][key] for key in
                            ('metric_families', 'pixels_per_mm', 'hit_rate_thresholds_mm', 'r2_policy', 'geometry')},
        'test_arrays_accessed': split == 'test', 'test_evaluated': split == 'test',
        'test_used_for_selection': False, 'training_performed': False, 'calibration_performed': False,
        'interpretation': 'Fixed roster; no test ranking. Seed SD does not estimate between-subject uncertainty.',
    }


def validation(prepared):
    verify_sources(prepared)
    path = OUTPUT / 'validation_summary.json'
    if path.exists():
        summary = read_json(path)
        require(summary['prepared_sha256'] == digest(OUTPUT / 'prepared.json'), 'Validation binding differs')
        _verify_evidence_files(summary)
        return summary
    require(not (OUTPUT / 'test_release.json').exists(), 'Development is closed after release')
    collected = _collect(prepared, 'validation')
    summary = _build_summary(prepared, collected, 'validation')
    # Confirm importing the20 core predictions has preserved all six registered scores.
    old = read_json(PRIOR / 'ensemble_validation_summary.json')
    for identity, row in summary['ensembles'].items():
        _parity(row['metrics'], old['ensembles']['candidates'][identity]['metrics'], prepared['config'], identity)
    verify_sources(prepared)
    freeze_json(path, summary)
    print('ALL106 VALIDATION PREDICTORS PASSED historical-metric replay. Test remains unopened until release.', flush=True)
    return summary


def freeze_selection(prepared, summary):
    verify_sources(prepared)
    require(summary['status'] == 'completed_validation' and summary['test_evaluated'] is False
            and summary['validation_parity_passed_for_all_members'] is True, 'Validation replay incomplete')
    _verify_evidence_files(summary)
    selection = {
        'schema_version': 2, 'status': 'frozen_before_test', 'protocol_id': PROTOCOL_ID,
        'prepared_sha256': digest(OUTPUT / 'prepared.json'),
        'validation_summary_sha256': digest(OUTPUT / 'validation_summary.json'),
        'winner_candidate_id': 'e12_NTP', 'test_ensemble_ids': list(ENSEMBLE_IDS),
        'test_reference_member_ids': [m['member_id'] for m in prepared['members']],
        'test_mean_baseline_id': prepared['mean_baseline']['member_id'], 'report_roster': prepared['report_roster'],
        'test_for_selection': False, 'test_arrays_accessed': False, 'test_evaluated': False,
        'calibration_stage': 'B+', 'calibration_started': False,
    }
    freeze_json(OUTPUT / 'selection.json', selection)
    return selection


def _verify_all_members(prepared):
    from .research_route4_direct_full_common import verification_scope
    print('VERIFY all105 frozen checkpoints and preprocessing before test release.', flush=True)
    with verification_scope():
        for number, member in enumerate(prepared['members'] + [prepared['mean_baseline']], 1):
            _state(status='verifying', phase='pre_test_integrity', active_member_id=member['member_id'],
                   active_number=number, total_members=106, cooling_seconds=0)
            _verify_one_member(member)
    _state(active_member_id=None)


def final_test(prepared, selection, open_test):
    require(open_test is True and prepared['config']['test_execution_enabled'] is True,
            'Explicit authorized test invocation required')
    verify_sources(prepared)
    require(read_json(OUTPUT / 'selection.json') == selection, 'Frozen selection differs')
    summary = read_json(OUTPUT / 'validation_summary.json')
    require(digest(OUTPUT / 'validation_summary.json') == selection['validation_summary_sha256'],
            'Validation summary changed')
    require(freeze_selection(prepared, summary) == selection, 'Selection is not frozen from authorized roster')
    # A resumed --phase test must reject changed weights/transforms before any
    # held-out target or feature row is decoded, not only before each prediction.
    _verify_all_members(prepared)
    release_path = OUTPUT / 'test_release.json'
    if release_path.exists():
        release = read_json(release_path)
    else:
        release = {
            'schema_version': 2, 'authorization': 'explicit_user_test_release_20261029',
            'released_at_utc': now(), 'prepared_sha256': digest(OUTPUT / 'prepared.json'),
            'selection_sha256': digest(OUTPUT / 'selection.json'),
            'selection_rule_locked': True, 'calibration_started': False,
        }
        freeze_json(release_path, release)
    # The new data guard verifies this release and all prerequisite evidence before test I/O.
    from .research_final_data import _release_guard
    _release_guard(prepared, release)
    _state(status='running', phase='test', test_release_recorded=True, cooling_seconds=0)
    completed = OUTPUT / 'test_summary.json'
    if completed.exists():
        result = read_json(completed)
        require(result['selection_sha256'] == digest(OUTPUT / 'selection.json')
                and result['release_sha256'] == digest(release_path)
                and result['prepared_sha256'] == digest(OUTPUT / 'prepared.json'), 'Completed test binding differs')
        _verify_evidence_files(result)
    else:
        collected = _collect(prepared, 'test', release=release)
        result = _build_summary(prepared, collected, 'test')
        result.update(selection_sha256=digest(OUTPUT / 'selection.json'), release_sha256=digest(release_path))
        verify_sources(prepared)
        freeze_json(completed, result)
    freeze_json(OUTPUT / 'closure.json', {
        'schema_version': 2, 'status': 'A_and_B_closed', 'protocol_id': PROTOCOL_ID,
        'prepared_sha256': digest(OUTPUT / 'prepared.json'), 'selection_sha256': digest(OUTPUT / 'selection.json'),
        'test_summary_sha256': digest(completed), 'report_rows': 28, 'calibration_stage': 'B+',
        'calibration_started': False, 'future_test_disclosure': prepared['config']['future_B_plus'],
    })
    _state(status='finished', phase='A_and_B_closed', finished_at_utc=now(), active_member_id=None,
           completed_members=106, test_evaluated=True)
    print('A/B FINAL TEST COMPLETE:28 fixed report rows;5 metric families. Calibration remains B+.', flush=True)
    for identity in ENSEMBLE_IDS:
        metrics = result['ensembles'][identity]['metrics']
        print(f'{identity}: RMSE={metrics["coordinate_rmse_mm"]:.4f}mm MEE={metrics["mean_euclidean_mm"]:.4f}mm '
              f'R2={metrics["r2_percent"]:.3f}% Acc50={metrics["hit_rate_50mm_percent"]:.3f}%', flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manual-run', action='store_true')
    parser.add_argument('--phase', choices=('prepare', 'validation', 'test', 'all'), default='validation')
    parser.add_argument('--open-test', action='store_true')
    parser.add_argument('--cooling-seconds', type=int, default=0)
    args = parser.parse_args(argv)
    require(args.manual_run, 'Explicit invocation required')
    require(args.cooling_seconds == 0, 'This approved final evaluation has no cooling pauses')
    require(not args.open_test or args.phase in ('test', 'all'), 'Test flag requires test/all phase')
    require(args.phase not in ('test', 'all') or args.open_test, 'Test/all requires --open-test')
    from .research_routes_common import exclusive_run
    with exclusive_run():
        try:
            prepared = prepare()
            if args.phase == 'prepare':
                return
            if args.phase == 'test':
                selection = read_json(OUTPUT / 'selection.json')
            else:
                summary = validation(prepared)
                selection = freeze_selection(prepared, summary)
                if args.phase == 'validation':
                    return
            final_test(prepared, selection, args.open_test)
        except BaseException as exc:
            if OUTPUT.exists():
                _state(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                       stopped_at_utc=now(), error_type=type(exc).__name__, error=str(exc))
            raise


if __name__ == '__main__':
    main(sys.argv[1:])
