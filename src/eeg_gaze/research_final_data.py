"""Authorized v2 final evaluation; every legacy test prohibition stays intact.

The test branch verifies frozen preparation, source bindings, release,
selection and all 106 validation prediction records before array/header I/O.
Only selected rows are subsequently decoded. Nothing runs on import.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .development_data import (
    PROTOCOL_ID, _manifest_metadata, _member_headers, _stat_key,
    _verified_archive_hash, load_development_split,
)
from .research_ensemble_data import EvaluationDataset
from .research_ensemble_data import alignment_hash, alignment_payload
from .research_final_common import (
    ROOT, OUTPUT, canonical_hash, digest, read_json, require, verify_sources,
)


FINAL_PROTOCOL = 'ab_final_test_v2_20261029'
RELEASE_AUTHORIZATION = 'explicit_user_test_release_20261029'
_ACCESS_CAPABILITY = object()


def _project_path(relative):
    require(isinstance(relative, str) and relative, 'Missing bound project path')
    value = Path(relative)
    require(not value.is_absolute() and '..' not in value.parts, 'Unsafe bound project path')
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT.resolve()), 'Bound path escapes the project')
    return path


def _prediction_record_path(relative):
    require(isinstance(relative, str) and relative, 'Missing validation prediction path')
    value = Path(relative)
    require(not value.is_absolute() and '..' not in value.parts, 'Unsafe validation prediction path')
    path = (OUTPUT / value).resolve()
    require(path.is_relative_to((OUTPUT / 'predictions/validation').resolve())
            and path.suffix == '.json', 'Validation evidence is outside its registered directory')
    return path


def _stamp(path):
    value = Path(path).stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _prepared_guard(prepared):
    require(isinstance(prepared, dict) and isinstance(prepared.get('config'), dict),
            'Frozen final preparation is required')
    require(prepared.get('protocol_id') == FINAL_PROTOCOL
            and prepared['config'].get('protocol_id') == FINAL_PROTOCOL,
            'Only the separately authorized final v2 protocol is accepted')
    require(_project_path(prepared['config'].get('output_root')) == OUTPUT.resolve(),
            'Final output root differs from the registered v2 directory')
    path = OUTPUT / 'prepared.json'
    require(read_json(path) == prepared, 'Passed preparation differs from frozen final evidence')
    require(prepared.get('test_arrays_accessed') is False and prepared.get('test_evaluated') is False,
            'Preparation must have been frozen before test access')
    verify_sources(prepared)
    return path


def _validation_evidence_guard(prepared, selection, prepared_hash):
    """Verify opaque prediction bytes and their metadata, without np.load."""
    path = OUTPUT / 'validation_summary.json'
    require(digest(path) == selection.get('validation_summary_sha256'),
            'Validation evidence changed after the selection freeze')
    summary = read_json(path)
    require(summary.get('status') == 'completed_validation'
            and summary.get('protocol_id') == prepared['protocol_id']
            and summary.get('prepared_sha256') == prepared_hash
            and summary.get('validation_parity_passed_for_all_members') is True
            and summary.get('test_arrays_accessed') is False
            and summary.get('test_evaluated') is False
            and summary.get('sample_count') == prepared['config']['expected_counts']['validation'],
            'All-member validation replay must pass before test access')
    members = prepared.get('members', [])
    baseline = prepared.get('mean_baseline', {})
    require(len(members) == 105 and isinstance(baseline.get('member_id'), str),
            'Final preparation must contain 105 members and the frozen mean baseline')
    roster = {member['member_id']: member for member in [*members, baseline]}
    require(len(roster) == 106, 'Duplicate or missing final reference identity')
    require(selection.get('test_reference_member_ids') == [member['member_id'] for member in members]
            and selection.get('test_mean_baseline_id') == baseline['member_id'],
            'Final test roster differs from the frozen preparation')
    evidence = summary.get('prediction_record_sha256')
    require(isinstance(evidence, dict) and len(evidence) == len(roster),
            'Validation evidence must bind every member and the mean baseline')
    seen = set()
    for relative, expected_hash in evidence.items():
        record_path = _prediction_record_path(relative)
        require(digest(record_path) == expected_hash, 'Frozen validation record changed')
        record = read_json(record_path)
        identity = record.get('member_id')
        require(identity in roster and identity not in seen
                and record.get('status') == 'completed' and record.get('split') == 'validation'
                and record.get('prepared_sha256') == prepared_hash
                and record.get('member_sha256') == canonical_hash(roster[identity])
                and record.get('alignment_sha256') == summary.get('alignment_sha256')
                and record.get('test_arrays_accessed') is False
                and record.get('test_evaluated') is False,
                'Validation prediction provenance is incomplete or changed')
        require(digest(record_path.with_suffix('.npz')) == record.get('prediction_sha256'),
                'Frozen validation prediction bytes changed')
        seen.add(identity)
    require(seen == set(roster), 'Validation replay omitted a registered member')
    return path


def _release_guard(prepared, release):
    # These two denials precede every filesystem operation, including hashes.
    require(isinstance(prepared, dict)
            and prepared.get('config', {}).get('test_execution_enabled') is True,
            'TEST ACCESS DENIED: the separate final v2 authorization is required')
    require(isinstance(release, dict)
            and release.get('authorization') == RELEASE_AUTHORIZATION,
            'TEST ACCESS DENIED: the explicit 2026-10-29 release is required')
    prepared_path = _prepared_guard(prepared)
    prepared_hash = digest(prepared_path)
    release_path, selection_path = OUTPUT / 'test_release.json', OUTPUT / 'selection.json'
    require(read_json(release_path) == release, 'Passed test release differs from frozen evidence')
    require(release.get('prepared_sha256') == prepared_hash
            and release.get('selection_sha256') == digest(selection_path)
            and release.get('selection_rule_locked') is True
            and release.get('calibration_started') is False,
            'Test release does not bind the frozen preparation and selection')
    selected = read_json(selection_path)
    require(selected.get('status') == 'frozen_before_test'
            and selected.get('protocol_id') == prepared['protocol_id']
            and selected.get('prepared_sha256') == prepared_hash
            and selected.get('test_for_selection') is False
            and selected.get('test_arrays_accessed') is False
            and selected.get('test_evaluated') is False,
            'Missing immutable pre-test selection')
    candidates = {row['candidate_id'] for row in prepared['candidate_specs']}
    selected_ids = selected.get('test_ensemble_ids')
    require(isinstance(selected_ids, list) and len(selected_ids) == len(set(selected_ids))
            and set(selected_ids) <= candidates
            and selected_ids == prepared['config']['test_ensemble_ids']
            and selected.get('winner_candidate_id') == prepared['config']['validation_selected_ensemble']
            and selected.get('winner_candidate_id') in selected_ids,
            'Final ensemble roster differs from the frozen candidate definitions')
    summary_path = _validation_evidence_guard(prepared, selected, prepared_hash)
    # Detect changed authorization metadata before any later row/map access.
    return tuple((path, _stamp(path)) for path in
                 (prepared_path, release_path, selection_path, summary_path))


class FinalEvaluationDataset(EvaluationDataset):
    """Exact legacy row representations, issued only by this guarded loader."""
    def __init__(self, *args, _authority=None, guard_files=(), **kwargs):
        require(_authority is _ACCESS_CAPABILITY, 'Use the authorized final split loader')
        super().__init__(*args, **kwargs)
        self._final_authority = _authority
        self._guard_files = tuple(guard_files)
        self._final_closed = False

    def _assert_final_access(self):
        require(self._final_authority is _ACCESS_CAPABILITY and not self._final_closed,
                'Final evaluation dataset is closed or unauthorized')
        for path, expected in self._guard_files:
            require(_stamp(path) == expected, 'Frozen final authorization changed while the dataset was open')

    def _ensure_maps(self):
        self._assert_final_access()
        return super()._ensure_maps()

    def close(self):
        super().close()
        self._final_closed = True


def _validated_partitions(policy, rows, partitions, certificate, expected_counts):
    """Validate all index/identity metadata without reading any EEG or XY."""
    require(set(partitions) == {'train', 'validation', 'test', 'excluded'},
            'Unexpected registered index partitions')
    require([row['sample_index'] for row in rows] == list(range(len(rows))),
            'Manifest source-index coverage is not canonical')
    seen_rows, seen_subjects, seen_components = set(), set(), set()
    for name in ('train', 'validation', 'test', 'excluded'):
        indices = partitions[name]
        require(indices.dtype == np.dtype('int64') and indices.ndim == 1
                and np.all(indices[1:] > indices[:-1])
                and (not len(indices) or (indices[0] >= 0 and indices[-1] < len(rows))),
                f'Invalid ordered source indices: {name}')
        expected_rows = [row['sample_index'] for row in rows
                         if (row['status'] == 'excluded' if name == 'excluded' else row['split'] == name)]
        require(indices.tolist() == expected_rows,
                f'Frozen index partition disagrees with manifest: {name}')
        current_rows = set(map(int, indices))
        require(not seen_rows & current_rows, 'Registered source-row partitions overlap')
        seen_rows.update(current_rows)
        require(len(indices) == certificate['sample_counts'][name], 'Certified partition count changed')
        if name == 'excluded':
            continue
        require(len(indices) > 0 and len(indices) == expected_counts[name],
                f'Registered final partition count differs: {name}')
        subjects, components = set(), set()
        for index in indices:
            row = rows[int(index)]
            subject, component = row.get('subject_id'), row.get('component_id')
            require(row.get('status') == 'retained' and isinstance(subject, str) and subject
                    and isinstance(component, str) and component
                    and row.get('candidate_subject_ids') == [subject]
                    and policy['subject_to_split'].get(subject) == name
                    and policy['component_to_split'].get(component) == name,
                    'Selected row lacks unambiguous subject/component partition identity')
            subjects.add(subject)
            components.add(component)
        require(not subjects & seen_subjects and not components & seen_components,
                'Train, validation and test identities/components overlap')
        seen_subjects.update(subjects)
        seen_components.update(components)
    require(seen_rows == set(range(len(rows))), 'Registered partitions do not cover all source rows')


def open_final_split(prepared, split, release=None):
    """Open validation, or final test only after full release verification.

    Constructing the returned object does not decode EEG or target rows.
    Nonselected partitions contribute only fixed indices and identity metadata;
    their EEG and target rows are never decoded by this loader.
    """
    require(split in ('validation', 'test'), 'Final evaluation accepts validation or released test only')
    if split == 'test':
        guard_files = _release_guard(prepared, release)
    else:
        prepared_path = _prepared_guard(prepared)
        guard_files = ((prepared_path, _stamp(prepared_path)),)
    data = prepared['data']
    directory = _project_path(data['split_dir'])
    certificate_path = directory / 'validation.json'
    require(digest(certificate_path) == data['validation_sha256'], 'Split validation certificate changed')
    # This existing loader verifies every certificate, source-code and archive
    # binding; it reads validation metadata only and never maps data on open.
    proof = load_development_split(data['archive_path'], directory, 'validation')
    try:
        require(proof.archive_sha256 == data['archive_sha256'], 'Final raw archive identity changed')
        certificate = read_json(certificate_path)
        require(digest(certificate_path) == data['validation_sha256'], 'Split certificate changed while opening')
        manifest_path = directory / 'split_manifest.json'
        payload = manifest_path.read_bytes()
        require(hashlib.sha256(payload).hexdigest()
                == certificate['input_artifact_sha256']['split_manifest.json'],
                'Frozen split manifest changed')
        policy, rows = _manifest_metadata(payload)
        require(policy.get('protocol_id') == PROTOCOL_ID
                and policy.get('archive_sha256') == data['archive_sha256'], 'Split protocol or archive differs')
        index_path = directory / 'split_indices.npz'
        with np.load(index_path, allow_pickle=False) as stored:
            require(set(stored.files) == {'train', 'validation', 'test', 'excluded'},
                    'Unexpected registered index members')
            partitions = {name: np.array(stored[name], copy=True) for name in stored.files}
        require(digest(index_path) == certificate['input_artifact_sha256']['split_indices.npz'],
                'Frozen source indices changed')
        _validated_partitions(policy, rows, partitions, certificate, prepared['config']['expected_counts'])
        indices = partitions[split]
        subjects = [rows[int(index)]['subject_id'] for index in indices]
        stored_ids = [rows[int(index)]['stored_label_id'] for index in indices]
        archive = Path(data['archive_path']).resolve()
        stat = _verified_archive_hash(archive, data['archive_sha256'])
        descriptors = _member_headers(archive)
        require(list(descriptors['EEG.npy']['shape']) == certificate['archive_schema']['shape']
                and descriptors['EEG.npy']['shape'][0] == len(rows)
                and _stat_key(archive) == stat, 'Raw source headers or identity changed')
        # Recheck the authorization stamps before returning a usable view.
        dataset = FinalEvaluationDataset(archive, split, indices, subjects, stored_ids,
            descriptors, data['archive_sha256'], stat,
            _authority=_ACCESS_CAPABILITY, guard_files=guard_files)
        dataset._assert_final_access()
        return dataset
    finally:
        proof.close()


def feature_alignment_evidence(dataset):
    """Verify selected Hilbert rows/XY/subject bijection after v2 authorization."""
    require(isinstance(dataset, FinalEvaluationDataset),
            'Published-feature alignment requires a guard-issued final dataset')
    dataset._assert_final_access()
    from .research_ensemble_references import feature_alignment_evidence as original_evidence
    result = original_evidence(dataset)
    dataset._assert_final_access()
    return result
