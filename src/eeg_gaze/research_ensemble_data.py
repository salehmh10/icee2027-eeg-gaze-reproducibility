"""Explicit final-evaluation reader; legacy development/test guards stay intact.

Only metadata and selected rows are read. The test branch requires frozen
validation selection and a separately persisted release token. No fitting.
"""
from __future__ import annotations

import numpy as np

from .development_data import (
    DevelopmentDataset, PROTOCOL_ID, _manifest_metadata, _member_headers,
    _verified_archive_hash, _stat_key, load_development_split,
)
from .research_ensemble_common import (
    ROOT, OUTPUT, canonical_hash, digest, read_json, require, project_path,
)


class EvaluationDataset(DevelopmentDataset):
    """Same neural interface plus exact selected-row float64 classical access."""
    def raw_eeg_129(self, index):
        position = self._position(index)
        self._ensure_maps()
        result = np.array(self._eeg[int(self._indices[position])], dtype=np.float64, copy=True)
        require(result.shape == (500, 129) and np.isfinite(result).all(), 'Invalid selected raw window')
        return result


def _release_guard(prepared, release):
    require(prepared['config'].get('test_execution_enabled') is True,
            'TEST ACCESS DENIED by the latest user instruction; no CLI flag overrides this protocol')
    require(prepared == read_json(OUTPUT / 'prepared.json'), 'Passed preparation differs from frozen evidence')
    require(isinstance(release, dict) and release.get('authorization') == 'explicit_manual_test_release',
            'Test requires an explicit recorded release')
    require(read_json(OUTPUT / 'test_release.json') == release, 'Test release differs from saved record')
    require(release['prepared_sha256'] == digest(OUTPUT / 'prepared.json'), 'Test preparation changed')
    require(release['selection_sha256'] == digest(OUTPUT / 'selection.json'), 'Frozen selection changed')
    selected = read_json(OUTPUT / 'selection.json')
    require(selected.get('status') == 'frozen_before_test'
            and selected.get('test_evaluated') is False
            and selected['prepared_sha256'] == release['prepared_sha256'], 'Missing pre-test selection')
    require(digest(OUTPUT / 'validation_summary.json') == selected['validation_summary_sha256'],
            'Validation evidence changed after selection')
    require(prepared['protocol_id'] == selected['protocol_id'], 'Selection protocol differs')


def open_evaluation_split(prepared, split, *, release=None):
    require(split in ('validation', 'test'), 'Evaluation permits validation or explicitly released test')
    if split == 'test':
        _release_guard(prepared, release)  # Reject before any array/header access.
    data = prepared['data']
    directory = project_path(data['split_dir'])
    require(digest(directory / 'validation.json') == data['validation_sha256'], 'Split certificate changed')
    # Reuse the complete legacy proof checks on validation metadata. Opening
    # this view maps no arrays and reads no EEG/XY until __getitem__ is called.
    proof_view = load_development_split(data['archive_path'], directory, 'validation')
    try:
        require(proof_view.archive_sha256 == data['archive_sha256'], 'Dataset identity changed')
        payload = (directory / 'split_manifest.json').read_bytes()
        policy, rows = _manifest_metadata(payload)
        require(policy['protocol_id'] == PROTOCOL_ID, 'Wrong split protocol')
        certificate = read_json(directory / 'validation.json')
        require(digest(directory / 'split_manifest.json') ==
                certificate['input_artifact_sha256']['split_manifest.json'], 'Manifest changed')
        index_path = directory / 'split_indices.npz'
        with np.load(index_path, allow_pickle=False) as stored:
            indices = np.array(stored[split], copy=True)
        require(digest(index_path) == certificate['input_artifact_sha256']['split_indices.npz'],
                'Index certificate changed')
        require(indices.dtype == np.dtype('int64') and indices.ndim == 1 and len(indices) > 0
                and np.all(indices[1:] > indices[:-1]), 'Invalid selected indices')
        require(indices.tolist() == [r['sample_index'] for r in rows if r['split'] == split],
                'Selected rows disagree with manifest')
        subjects, stored_ids = [], []
        for index in indices:
            row = rows[int(index)]
            subject = row['subject_id']
            require(row['status'] == 'retained' and isinstance(subject, str)
                    and row['candidate_subject_ids'] == [subject]
                    and policy['subject_to_split'].get(subject) == split
                    and policy['component_to_split'].get(row['component_id']) == split,
                    'Selected row lacks unambiguous identity/component separation')
            subjects.append(subject)
            stored_ids.append(row['stored_label_id'])
        require(len(indices) == certificate['sample_counts'][split]
                == prepared['config']['expected_counts'][split], 'Selected count differs')
        forbidden = ('train', 'validation') if split == 'test' else ('train',)
        require(not set(subjects) & {r['subject_id'] for r in rows if r['split'] in forbidden},
                'Held-out subjects overlap training')
        from pathlib import Path
        archive = Path(data['archive_path']).resolve()
        stat = _verified_archive_hash(archive, data['archive_sha256'])
        descriptors = _member_headers(archive)
        require(list(descriptors['EEG.npy']['shape']) == certificate['archive_schema']['shape']
                and _stat_key(archive) == stat, 'Source headers/identity changed')
        return EvaluationDataset(archive, split, indices, subjects, stored_ids, descriptors,
                                 data['archive_sha256'], stat)
    finally:
        proof_view.close()


def alignment_payload(dataset):
    """No EEG reads; canonical targets in both historically used precisions."""
    targets64 = np.stack([dataset.target_xy(i, dtype=np.float64) for i in range(len(dataset))])
    indices = np.array(dataset.indices, dtype=np.int64)
    subjects = np.asarray(dataset.subject_ids, dtype=str)
    return {'source_indices': indices, 'subject_ids': subjects,
            'targets_xy': targets64.astype(np.float32), 'targets_xy_float64': targets64}


def alignment_hash(payload):
    return canonical_hash({name: array.tolist() for name, array in payload.items()})
