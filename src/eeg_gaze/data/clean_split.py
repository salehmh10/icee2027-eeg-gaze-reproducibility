"""Construct a conservative subject split from source and overlap evidence.

Only windows with one consistent source subject identity are retained. The
historical paper split remains unverified. The reference ceil/ordered 70/15/15
rule is applied to independent subject components, never NPZ label IDs.
No gaze distribution, model result, or seed search chooses evaluation subjects.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .io import emit, open_npz, sha256_file, write_json
from .deduplicate import select_nonoverlapping


def subject_key(subject):
    return int(subject[2:])


class UnionFind:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left, right):
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[max((left, right), key=subject_key)] = min((left, right), key=subject_key)

    def union_all(self, items):
        items = sorted(set(items), key=subject_key)
        for item in items[1:]:
            self.union(items[0], item)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--artifacts-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    directory = args.artifacts_dir
    write_json(directory/'validation.json', {
        'status': 'pending_revalidation', 'accepted_for_training': False,
        'reason': 'A split build invalidates the previous validation until all checks pass again',
    })
    mapping_path = directory/'sample_source_mapping.json'
    records_path = directory/'source_records.json'
    edges_path = directory/'overlap_window_edges.npz'
    overlap_path = directory/'overlap_summary.json'
    identity_path = directory/'source_identity_evidence.json'
    mapping = json.loads(mapping_path.read_text(encoding='utf8'))
    records = json.loads(records_path.read_text(encoding='utf8'))
    overlap = json.loads(overlap_path.read_text(encoding='utf8'))
    identity = json.loads(identity_path.read_text(encoding='utf8'))
    quarantined_recordings = set(identity['quarantine_recording_ids'])
    archive_sha = sha256_file(args.archive)
    if archive_sha != mapping['summary']['archive_sha256']:
        raise ValueError('Mapping is bound to a different NPZ')
    if (identity['archive_sha256'] != archive_sha or
            identity['source_records_sha256'] != sha256_file(records_path)):
        raise ValueError('Source identity evidence is stale')
    overlap_sha = overlap.get('archive_sha256', overlap.get('input_sha256', overlap.get('sha256')))
    if overlap_sha != archive_sha:
        raise ValueError('Overlap evidence is not bound to this complete archive SHA256')
    eeg, labels, _ = open_npz(args.archive)
    samples = mapping['samples']
    if [s['sample_index'] for s in samples] != list(range(len(eeg))):
        raise ValueError('Source mapping does not cover each original index once')
    record_by_id = {r['recording_id']: r for r in records['records']}
    # Every plausible published identity is a leakage constraint. A copied source
    # does not establish that its two folder names belong to the same person.
    subjects_for_row = [sorted({p for m in s['matches'] for p in
        [m['subject_id'], *record_by_id[m['recording_id']]['comment_subject_ids']]},
        key=subject_key) for s in samples]
    all_subjects = sorted({p for r in records['records'] for p in
        [r['subject_id'], *r['comment_subject_ids']]}, key=subject_key)
    union = UnionFind(all_subjects)
    for record in records['records']:
        union.union_all([record['subject_id'], *record['comment_subject_ids']])
    for identity_edge in identity['identity_union_edges']:
        union.union_all(identity_edge)
    for subjects in subjects_for_row:
        union.union_all(subjects)
    adjacency = [set() for _ in samples]
    with np.load(edges_path, allow_pickle=False) as z:
        left, right = z['left_index'], z['right_index']
        for a, b in zip(left, right):
            a, b = int(a), int(b)
            if not (0 <= a < b < len(samples)):
                raise ValueError('Invalid overlap edge')
            adjacency[a].add(b)
            adjacency[b].add(a)
            union.union_all(subjects_for_row[a] + subjects_for_row[b])
    # Independent structural cross-check against recovered source intervals.
    by_recording = defaultdict(set)
    for sample in samples:
        for match in sample['matches']:
            by_recording[match['recording_id']].add((match['start_sample_zero_based'],
                match['end_sample_exclusive'], sample['sample_index']))
    temporal_edges = set()
    for intervals in by_recording.values():
        active = []
        for start, end, index in sorted(intervals):
            active = [v for v in active if v[1] > start]
            for _, _, other in active:
                if index == other:
                    continue
                a, b = sorted((index, other))
                if b not in adjacency[a]:
                    raise ValueError(f'Source interval overlap missing from signal audit: {a}/{b}')
                temporal_edges.add((a, b))
            active.append((start, end, index))
    # Entire conflicting EEG groups are quarantined, even if one row has a valid source label.
    full_groups = defaultdict(list)
    for sample in samples:
        full_groups[sample['eeg_sha256']].append(sample['sample_index'])
    conflicting = set()
    for group in full_groups.values():
        if len(group) > 1:
            first = group[0]
            if not all(np.array_equal(eeg[first], eeg[i]) for i in group[1:]):
                raise ValueError('Stale whole-window fingerprint evidence')
            if not all(np.array_equal(labels[first, 1:], labels[i, 1:]) for i in group[1:]):
                conflicting.update(group)
    rows, excluded = [], set()
    for sample, candidate_subjects in zip(samples, subjects_for_row):
        index = sample['sample_index']
        matches = sample['matches']
        reason = None
        if index in conflicting:
            reason = 'identical_eeg_conflicting_xy'
        elif any(m['recording_id'] in quarantined_recordings for m in matches):
            reason = 'recording_gaze_ground_truth_conflict'
        elif not matches:
            reason = 'source_unmatched'
        elif any(not m['xy_exact_equal'] for m in matches):
            reason = 'source_xy_conflict'
        elif not candidate_subjects:
            reason = 'source_identity_missing'
        elif len(candidate_subjects) != 1:
            reason = 'ambiguous_source_subject'
        elif any(not record_by_id[m['recording_id']]['identity_metadata_agrees'] or
                 record_by_id[m['recording_id']]['comment_subject_ids'] != candidate_subjects
                 for m in matches):
            reason = 'source_identity_metadata_conflict'
        if reason:
            excluded.add(index)
        canonical = min(matches, key=lambda m:(m['recording_id'],m['start_sample_zero_based'],m['event_index_zero_based'])) if matches else None
        rows.append({
            'sample_index': index, 'stored_label_id': sample['stored_label_id'],
            'status': 'excluded' if reason else 'retained', 'exclusion_reason': reason,
            'witness_index': None, 'subject_id': candidate_subjects[0] if len(candidate_subjects)==1 else None,
            'candidate_subject_ids': candidate_subjects, 'component_id': None, 'split': None,
            'source_match': canonical, 'source_match_count': len(matches),
            'identity_status': 'single_published_identity' if len(candidate_subjects)==1 else 'ambiguous_grouped_conservatively',
        })
    kept, witnesses, certificate = select_nonoverlapping(len(samples), left, right, excluded)
    for index, witness in witnesses.items():
        rows[index].update(status='excluded', exclusion_reason='shared_eeg_timevector', witness_index=witness)
    component_subjects = defaultdict(list)
    for subject in all_subjects:
        component_subjects[union.find(subject)].append(subject)
    active_roots = {union.find(rows[i]['candidate_subject_ids'][0]) for i in kept}
    ordered_components = sorted(active_roots, key=subject_key)
    count = len(ordered_components)
    n_val = n_test = math.ceil(.15*count)
    n_train = count-n_val-n_test
    if min(n_train,n_val,n_test) < 1:
        raise ValueError('Too few independent subject components for three splits')
    split_roots = {
        'train': ordered_components[:n_train],
        'validation': ordered_components[n_train:n_train+n_val],
        'test': ordered_components[n_train+n_val:],
    }
    group_to_split = {root: None for root in component_subjects}
    group_to_split.update({root: part for part, roots in split_roots.items() for root in roots})
    subject_to_split = {subject: group_to_split[union.find(subject)] for subject in all_subjects}
    for row in rows:
        if row['subject_id']:
            row['component_id'] = union.find(row['subject_id'])
        elif row['candidate_subject_ids']:
            row['component_id'] = union.find(row['candidate_subject_ids'][0])
        if row['status'] == 'retained':
            row['split'] = group_to_split[row['component_id']]
    indices = {part: np.asarray([r['sample_index'] for r in rows if r['split']==part],dtype='<i8')
               for part in ('train','validation','test')}
    indices['excluded'] = np.asarray([r['sample_index'] for r in rows if r['status']=='excluded'],dtype='<i8')
    policy = {
        'protocol_id': 'eegvit_subject_disjoint_identity_only_v2',
        'require_unambiguous_subject_identity': True,
        'subject_identity_evidence': 'one published identity shared by every matching source folder and Original-file metadata; no biological identity inferred from EEG',
        'archive_sha256': archive_sha, 'archive_path': str(args.archive.resolve()),
        'exact_split_status': 'unverified', 'clean_split_status': 'built',
        'validation_authority': 'validation.json must pass and bind the current manifest and input artifact hashes',
        'reference_repository': 'https://github.com/ruiqiRichard/EEGViT',
        'reference_commit': '03a4730f2fde195e3d1f68091b6a0f5be39a603d',
        'reference_paper': 'https://arxiv.org/abs/2308.00454',
        'nominal_ratios': [0.70,0.15,0.15],
        'allocation_rule': 'numeric subject-component order; ceil(0.15*N) validation and test; remainder train',
        'component_interpretation': 'leakage constraints, not proof that different subject names are one person',
        'subject_components': {root: component_subjects[root] for root in sorted(component_subjects, key=subject_key)},
        'subject_to_split': subject_to_split, 'component_to_split': group_to_split,
        'seed': None, 'seed_search': False, 'target_distribution_used_for_partition': False,
        'deduplication_rule': 'quarantine source/whole-label conflicts and ambiguous subject assignments; maximum independent set of the verified bipartite overlap graph',
        'deduplication_optimality': 'maximum retained sample count conditional on this graph and the quarantined rows; matching/cover certificate stored separately',
        'overlap_rule': 'no shared complete 129-channel timevector between any two retained windows',
        'metadata_missing_rule': 'exclude unmatched, ambiguous or inconsistent source identities; union all plausible identities before exclusion to preserve conservative leakage constraints',
        'balance_policy': 'retain all eligible samples; no downsampling, duplication, weighting or target-distribution-based reassignment',
        'input_artifact_sha256': {p.name:sha256_file(p) for p in (mapping_path,records_path,edges_path,overlap_path,identity_path)},
        'code_sha256': sha256_file(Path(__file__)),
        'deduplication_code_sha256': sha256_file(Path(__file__).with_name('deduplicate.py')),
        'training_started': False,
    }
    subject_counts = Counter(rows[i]['subject_id'] for i in kept)
    counts_array = np.asarray(list(subject_counts.values()), dtype=np.float64)
    summary = {
        'original_samples': len(rows), 'retained_samples': len(kept),
        'excluded_samples': len(indices['excluded']),
        'exclusion_reasons': dict(Counter(r['exclusion_reason'] for r in rows if r['status']=='excluded')),
        'split_sample_counts': {part:len(indices[part]) for part in ('train','validation','test')},
        'split_subjects': {part:sorted({p for i in indices[part] for p in rows[int(i)]['candidate_subject_ids']}, key=subject_key) for part in ('train','validation','test')},
        'split_component_counts': {part:len(roots) for part, roots in split_roots.items()},
        'all_source_subject_count':len(all_subjects), 'independent_component_count':count,
        'inactive_component_ids':[root for root in sorted(component_subjects, key=subject_key) if root not in active_roots],
        'quarantined_recording_ids':sorted(quarantined_recordings),
        'signal_overlap_edge_count':sum(map(len,adjacency))//2,
        'source_interval_edge_count':len(temporal_edges),
        'identity_ambiguous_retained_samples':sum(len(rows[i]['candidate_subject_ids'])>1 for i in kept),
        'retained_subject_id_count':len(subject_counts),
        'subject_sample_counts':{s:subject_counts[s] for s in sorted(subject_counts,key=subject_key)},
        'split_subject_id_counts':{part:len({rows[int(i)]['subject_id'] for i in indices[part]}) for part in ('train','validation','test')},
        'subject_balance':{'minimum':int(counts_array.min()),'maximum':int(counts_array.max()),
                          'mean':float(counts_array.mean()),'median':float(np.median(counts_array)),
                          'population_std':float(counts_array.std()),
                          'coefficient_of_variation':float(counts_array.std()/counts_array.mean()),
                          'maximum_to_minimum_ratio':float(counts_array.max()/counts_array.min())},
        'retained_index_sha256':hashlib.sha256(np.asarray(sorted(kept),dtype='<i8').tobytes()).hexdigest(),
        'exact_split_status':'unverified', 'clean_split_status':'built',
    }
    write_json(directory/'split_manifest.json', {'policy':policy,'summary':summary,'samples':rows})
    np.savez(directory/'split_indices.npz', **indices)
    write_json(directory/'deduplication_certificate.json', certificate)
    write_json(directory/'split_summary.json', summary)
    emit('split_built', **summary)


if __name__ == '__main__':
    main()
