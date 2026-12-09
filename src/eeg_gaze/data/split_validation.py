"""Independent validation of source identity, clean membership and signal overlap.

This module never imports the mapping, overlap or split construction algorithms.
All original signal files are opened read-only. Only validation.json is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.io import loadmat

from .io import emit, open_npz, sha256_file, write_json

SPLITS = ('train', 'validation', 'test')
STRICT_PROTOCOL_ID = 'eegvit_subject_disjoint_identity_only_v2'
CHANNELS = [f'E{i}' for i in range(1, 129)] + ['Cz']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def indexed_rows(rows, count, name):
    indices = [row['sample_index'] for row in rows]
    require(all(type(i) is int for i in indices), f'{name}: noninteger sample index')
    require(len(indices) == count and len(set(indices)) == count,
            f'{name}: duplicate or missing sample index')
    require(set(indices) == set(range(count)), f'{name}: sample index coverage mismatch')
    return {row['sample_index']: row for row in rows}


def verify_manifest(manifest, mapping, labels, index_arrays, record_rows=(), quarantine_recording_ids=()):
    """Check index accounting and every plausible source person's split."""
    count = len(labels)
    samples = indexed_rows(manifest['samples'], count, 'split manifest')
    mapped = indexed_rows(mapping['samples'], count, 'source mapping')
    policy = manifest['policy']
    require(policy['exact_split_status'] == 'unverified', 'Unsupported historical split claim')
    require(policy.get('protocol_id') == STRICT_PROTOCOL_ID, 'Strict identity v2 protocol is required')
    require(policy.get('require_unambiguous_subject_identity') is True,
            'Strict unambiguous subject identity flag is required')
    subject_to_split = policy['subject_to_split']
    subject_components = policy['subject_components']
    records = {r['recording_id']: r for r in record_rows}
    require(len(records) == len(record_rows), 'Duplicate recording ID')
    require(all(s in (*SPLITS, None) for s in subject_to_split.values()), 'Invalid subject split')
    quarantined = set(quarantine_recording_ids)
    require(quarantined <= records.keys(), 'Quarantine references unknown source recordings')
    component_of = {}
    for component, subjects in subject_components.items():
        require(subjects and len(subjects) == len(set(subjects)), 'Empty/duplicate subject component')
        for subject in subjects:
            require(subject not in component_of, 'Subject belongs to multiple components')
            component_of[subject] = str(component)
        require(set(subjects) <= subject_to_split.keys(), 'Subject component lacks split assignment')
        roles = {subject_to_split[s] for s in subjects}
        require(len(roles) <= 1, 'Source identity component leaks across splits')
        if 'component_to_split' in policy:
            require(policy['component_to_split'].get(str(component)) == next(iter(roles)),
                    'Component assignment disagrees with candidate identity assignments')
    # Check every source record before looking at retained/excluded status.
    # Folder and Original-file identities are aliases/dependencies, not a claim
    # that either contradictory name is the verified biological identity.
    for record in record_rows:
        aliases = {record['subject_id'], *record.get('comment_subject_ids', [])}
        require(aliases <= component_of.keys(), 'Source identity alias missing from components')
        require(len({component_of[s] for s in aliases}) == 1, 'Source metadata conflict is not grouped')
    expected = {name: [] for name in (*SPLITS, 'excluded')}
    subjects_by_split = {s: set() for s in SPLITS}
    components_by_split = {s: set() for s in SPLITS}
    matches_by_recording = defaultdict(list)
    for index in range(count):
        row, source_row = samples[index], mapped[index]
        require(row['stored_label_id'] == source_row['stored_label_id'] == labels[index, 0],
                f'Stored ID mismatch at sample {index}')
        require(row['status'] in ('retained', 'excluded'), f'Invalid status at sample {index}')
        candidates = set()
        for match in source_row['matches']:
            candidates.add(match['subject_id'])
            require(match['recording_id'] in records, f'Source recording missing from inventory: {index}')
            record = records[match['recording_id']]
            require(record['subject_id'] == match['subject_id'], f'Source folder identity changed: {index}')
            candidates.update(record.get('comment_subject_ids', []))
        require(set(row['candidate_subject_ids']) == candidates,
                f'Candidate subject set changed: {index}')
        expected_subject = next(iter(candidates)) if len(candidates) == 1 else None
        require(row['subject_id'] == expected_subject, f'Ambiguous source identity asserted as unique: {index}')
        if candidates:
            require(candidates <= component_of.keys(), f'Sample candidate absent from components: {index}')
            require(len({component_of[s] for s in candidates}) == 1,
                    f'Source aliases straddle identity components: {index}')
            require(str(row['component_id']) == component_of[next(iter(candidates))],
                    f'Incorrect identity component: {index}')
        if row['status'] == 'excluded':
            require(row['split'] is None, f'Excluded sample assigned a split: {index}')
            require(bool(row.get('exclusion_reason')), f'Excluded sample lacks reason: {index}')
            witness = row.get('witness_index')
            require(witness is None or (type(witness) is int and 0 <= witness < count and witness != index),
                    f'Invalid exclusion witness: {index}')
            expected['excluded'].append(index)
            continue
        split = row['split']
        require(len(candidates) == 1 and len(row['candidate_subject_ids']) == 1
                and row['subject_id'] is not None,
                f'Retained sample lacks a single published subject identity: {index}')
        require(split in SPLITS, f'Retained sample lacks valid split: {index}')
        require(not row.get('exclusion_reason'), f'Retained sample has exclusion reason: {index}')
        require(source_row['matches'], f'Retained sample lacks source match: {index}')
        require(row.get('source_match') in source_row['matches'], f'Unverified selected source match: {index}')
        component = str(row['component_id'])
        for subject in candidates:
            require(subject_to_split.get(subject) == split, f'Subject split leakage: {subject}')
            require(component_of.get(subject) == component, f'Incorrect identity component: {index}')
        subjects_by_split[split].update(candidates)
        components_by_split[split].add(component)
        expected[split].append(index)
        for match in source_row['matches']:
            record = records[match['recording_id']]
            require(record.get('identity_metadata_agrees') is True
                    and record.get('comment_subject_ids') == [row['subject_id']],
                    f'Retained source identity metadata is ambiguous or inconsistent: {index}')
            require(match['recording_id'] not in quarantined,
                    f'Retained sample references quarantined source: {index}')
            start, end = match['start_sample_zero_based'], match['end_sample_exclusive']
            require(type(start) is int and type(end) is int and start >= 0 and end-start == 500,
                    f'Invalid source interval: {index}')
            require(match['xy_exact_equal'] is True and np.array_equal(match['source_xy'], labels[index, 1:]),
                    f'Source XY mismatch: {index}')
            matches_by_recording[match['recording_id']].append((index, match))
    require(set(index_arrays) == set(expected), 'Unexpected split_indices keys')
    for role, indices in expected.items():
        actual = index_arrays[role]
        require(actual.ndim == 1 and actual.dtype == np.dtype('int64'), f'Invalid index array: {role}')
        require(np.array_equal(actual, np.asarray(indices, dtype=np.int64)), f'Index array disagrees: {role}')
    for first, second in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
        require(not subjects_by_split[first] & subjects_by_split[second], 'Subject split intersection')
        require(not components_by_split[first] & components_by_split[second], 'Component split intersection')
    if 'summary' in manifest:
        summary = manifest['summary']
        require(summary['split_sample_counts'] == {s: len(expected[s]) for s in SPLITS},
                'Split summary sample counts disagree')
        require(all(set(summary['split_subjects'][s]) == subjects_by_split[s] for s in SPLITS),
                'Split summary candidate identity sets disagree')
        require(summary['split_component_counts'] == {s: len(components_by_split[s]) for s in SPLITS},
                'Split summary component counts disagree')
    return expected, matches_by_recording, subjects_by_split, components_by_split


def verify_deduplication_certificate(manifest, certificate, left, right):
    """Check a matching/cover equality proof without invoking its constructor.

    A disjoint matching is a lower bound on every vertex cover. An equally sized
    valid cover attains that bound, proving the retained complement is maximum.
    The certificate applies only after externally quarantined rows are removed.
    """
    samples = indexed_rows(manifest['samples'], len(manifest['samples']), 'certificate manifest')
    count = len(samples)
    require(len(left) == len(right), 'Certificate input edge lengths differ')
    edges = set()
    for a, b in zip(left, right):
        require(np.issubdtype(type(a), np.integer) and np.issubdtype(type(b), np.integer),
                'Certificate input edge is not integral')
        a, b = int(a), int(b)
        require(0 <= a < b < count, 'Certificate input edge is invalid')
        edges.add((a, b))
        # Dependency grouping must survive removal of either endpoint.
        aliases = set(samples[a]['candidate_subject_ids']) | set(samples[b]['candidate_subject_ids'])
        components = {component for component, members in manifest['policy']['subject_components'].items()
                      if aliases.intersection(members)}
        require(len(components) <= 1, 'Excluded overlap dependency was split between identity components')
    blocked = {i for i, row in samples.items()
               if row['status'] == 'excluded' and row['exclusion_reason'] != 'shared_eeg_timevector'}
    retained = {i for i, row in samples.items() if row['status'] == 'retained'}
    eligible = set(range(count)) - blocked
    eligible_edges = {(a, b) for a, b in edges if a in eligible and b in eligible}

    def index_set(key):
        values = certificate[key]
        require(all(type(v) is int and 0 <= v < count for v in values), f'Invalid certificate indices: {key}')
        require(len(values) == len(set(values)), f'Duplicate certificate indices: {key}')
        return set(values)

    require(index_set('blocked_indices') == blocked, 'Certificate blocked indices disagree with manifest')
    cover = index_set('minimum_vertex_cover')
    require(cover <= eligible, 'Certificate cover includes a blocked vertex')
    matching = certificate['matching_pairs']
    used = set()
    for pair in matching:
        require(isinstance(pair, list) and len(pair) == 2 and all(type(v) is int for v in pair),
                'Invalid certificate matching pair')
        a, b = pair
        require(a < b and (a, b) in eligible_edges, 'Certificate matching is not an eligible edge')
        require(a not in used and b not in used, 'Certificate matching shares an endpoint')
        used.update((a, b))
    require(all(a in cover or b in cover for a, b in eligible_edges),
            'Certificate vertex cover leaves an uncovered edge')
    require(len(matching) == len(cover), 'Certificate matching and cover sizes differ')
    require(retained == eligible - cover, 'Retained indices differ from certified maximum complement')
    for i in cover:
        witness = samples[i].get('witness_index')
        require(witness in retained and tuple(sorted((i, witness))) in eligible_edges,
                'Excluded overlap sample lacks a retained matching witness')
    partition_left, partition_right = index_set('left_partition'), index_set('right_partition')
    nonisolated = {v for edge in eligible_edges for v in edge}
    require(not partition_left & partition_right and partition_left | partition_right == nonisolated,
            'Certificate bipartition membership is invalid')
    require(all((a in partition_left) != (b in partition_left) for a, b in eligible_edges),
            'Certificate edge does not cross bipartition')
    facts = {'n_total': count, 'n_blocked': len(blocked), 'n_eligible': len(eligible),
             'input_edge_count': len(left), 'unique_edge_count': len(edges),
             'n_edges_after_blocking': len(eligible_edges),
             'ignored_edges_incident_to_blocked': len(edges)-len(eligible_edges),
             'isolated_eligible_count': len(eligible)-len(nonisolated),
             'matching_size': len(matching), 'minimum_vertex_cover_size': len(cover),
             'retained_count': len(retained), 'maximum_retained_count': len(eligible)-len(matching),
             'witness_count': len(cover)}
    for key, expected in facts.items():
        require(certificate[key] == expected, f'Certificate count disagrees: {key}')
    return {**facts, 'independently_verified': True,
            'scope': 'maximum retained count for the supplied overlap graph after quarantines'}


def verify_intervals(matches_by_recording):
    """All source matches count, including ambiguous aliases of a retained row."""
    checked = 0
    for recording, matches in matches_by_recording.items():
        intervals = sorted({(m['start_sample_zero_based'], m['end_sample_exclusive'], index)
                            for index, m in matches})
        active = []
        for start, end, index in intervals:
            active = [(stop, other) for stop, other in active if stop > start]
            require(all(other == index for _, other in active),
                    f'Retained source intervals overlap in {recording}, sample {index}')
            active.append((end, index))
            checked += 1
    return checked


def verify_unique_timevectors(eeg, retained_indices, progress=emit):
    """Independent global numeric comparison, using columns 1/90 as candidates.

    At 21,464 x 500 timestamps, keys, ordering and collision work arrays use
    well below 1 GB. Full vectors are inspected only within key collisions.
    Signed zeros compare numerically equal, including in secondary hashes.
    """
    retained = np.sort(np.asarray(retained_indices, dtype=np.int64))
    require(len(retained) == len(set(retained.tolist())), 'Duplicate retained index')
    require(eeg.ndim == 3 and eeg.shape[2] == 129, 'Expected 129 EEG channels')
    width = eeg.shape[1]
    total = len(retained) * width
    first = np.empty(total, dtype=np.float64)
    second = np.empty(total, dtype=np.float64)
    for ordinal, sample_index in enumerate(retained):
        window = eeg[int(sample_index)]
        require(np.isfinite(window).all(), f'Nonfinite retained EEG: {sample_index}')
        first[ordinal*width:(ordinal+1)*width] = window[:, 1]
        second[ordinal*width:(ordinal+1)*width] = window[:, 90]
        if ordinal % 2000 == 0:
            progress('independent_overlap_keys', processed=ordinal, total=len(retained))
    order = np.lexsort((second, first))
    first = first[order]
    second = second[order]
    edges = np.flatnonzero((first[:-1] == first[1:]) & (second[:-1] == second[1:]))
    del first, second
    position = 0
    groups, comparisons = 0, 0
    while position < len(edges):
        left = int(edges[position])
        last = left
        position += 1
        while position < len(edges) and edges[position] == last+1:
            last = int(edges[position])
            position += 1
        # Sorting fixed-width hashes bounds memory even if both key channels
        # are constant throughout millions of otherwise different vectors.
        if last+2-left > 10000:
            size = last+2-left
            fingerprints = np.empty(size, dtype='V32')
            for offset in range(size):
                original = int(order[left+offset])
                sample = int(retained[original // width])
                vector = np.array(eeg[sample, original % width], dtype='<f8', copy=True)
                vector[vector == 0] = 0.0
                fingerprints[offset] = hashlib.sha256(vector.tobytes()).digest()
            hash_order = np.argsort(fingerprints, kind='stable')
            previous_group = 0
            for end_group in range(1, size+1):
                if end_group < size and fingerprints[hash_order[end_group]] == fingerprints[hash_order[previous_group]]:
                    continue
                for first_position in range(previous_group, end_group):
                    a = int(order[left+int(hash_order[first_position])])
                    sample_a, time_a = int(retained[a // width]), a % width
                    for other_position in range(first_position+1, end_group):
                        b = int(order[left+int(hash_order[other_position])])
                        sample_b, time_b = int(retained[b // width]), b % width
                        if sample_a == sample_b:
                            continue
                        comparisons += 1
                        require(not np.array_equal(eeg[sample_a, time_a], eeg[sample_b, time_b]),
                                f'Shared exact timevector: samples {sample_a}/{sample_b}, '
                                f'timestamps {time_a}/{time_b}')
                previous_group = end_group
            del fingerprints, hash_order
            groups += 1
            continue
        # Hashes only filter candidates; a duplicate always requires full equality.
        seen = defaultdict(list)
        for sorted_position in range(left, last+2):
            original = int(order[sorted_position])
            sample = int(retained[original // width])
            timestamp = original % width
            vector = np.array(eeg[sample, timestamp], dtype='<f8', copy=True)
            vector[vector == 0] = 0.0
            digest = hashlib.sha256(vector.tobytes()).digest()
            for previous_sample, previous_timestamp in seen[digest]:
                if previous_sample == sample:
                    continue
                comparisons += 1
                require(not np.array_equal(eeg[previous_sample, previous_timestamp], vector),
                        f'Shared exact timevector: samples {previous_sample}/{sample}, '
                        f'timestamps {previous_timestamp}/{timestamp}')
            # Same-window repeats need only one representative per digest.
            if not any(s == sample for s, _ in seen[digest]):
                seen[digest].append((sample, timestamp))
        groups += 1
    progress('independent_overlap_complete', timevectors=total, candidate_groups=groups)
    return {'timevectors_checked': total, 'candidate_groups': groups,
            'full_vector_comparisons': comparisons, 'shared_vectors_between_windows': 0,
            'candidate_channels_zero_based': [1, 90]}


def verify_sources(source_root, record_rows, matches_by_recording, eeg, labels,
                   verify_values=True, progress=emit):
    records = {r['recording_id']: r for r in record_rows}
    require(len(records) == len(record_rows), 'Duplicate recording ID')
    require(set(matches_by_recording) <= set(records), 'Source recording missing from inventory')
    root = source_root.resolve()
    checked_windows = 0
    source_hashes = {}
    for ordinal, (recording, record) in enumerate(sorted(records.items())):
        path = (root / record['relative_path']).resolve()
        require(path.is_relative_to(root), 'Source path escapes source root')
        require(path.parent.name.upper() == record['subject_id'], f'Source folder label mismatch: {recording}')
        require(path.stem == recording, f'Source recording filename mismatch: {recording}')
        before = path.stat()
        digest = sha256_file(path)
        require(digest == record['sha256'], f'Source hash mismatch: {recording}')
        source_hashes[recording] = digest
        matches = matches_by_recording.get(recording, [])
        if verify_values:
            source = loadmat(path, simplify_cells=True)['sEEG']
            data = source['data']
            require(data.ndim == 2 and data.shape[0] >= 129 and data.dtype.kind == 'f',
                    f'Invalid MAT signal layout: {recording}')
            require(float(source['srate']) == 500, f'Wrong MAT sampling rate: {recording}')
            require([str(c['labels']) for c in source['chanlocs'][:129]] == CHANNELS,
                    f'Wrong MAT channel order: {recording}')
            found_subjects = {x.upper() for x in re.findall(r'\bEP\d+\b', str(source.get('comments', '')), re.I)}
            require(found_subjects == set(record.get('comment_subject_ids', [])),
                    f'MAT metadata alias inventory mismatch: {recording}')
            require(record['identity_metadata_agrees'] is (found_subjects == {record['subject_id']}),
                    f'MAT metadata agreement flag mismatch: {recording}')
            if matches:
                require(found_subjects == {record['subject_id']},
                        f'Retained MAT lacks an unambiguous published subject identity: {recording}')
            events = source['event']
            active, allowed_events = True, set()
            for event_index, event in enumerate(events):
                kind = str(event['type']).strip()
                if kind == '55':
                    active = True
                elif kind == '56':
                    active = False
                if active and kind in ('L_fixation', 'R_fixation') and float(event['duration']) >= 500:
                    allowed_events.add(event_index)
            for index, match in matches:
                require(match['source_relative_path'] == record['relative_path'], f'Source path mismatch: {index}')
                require(match['subject_id'] == record['subject_id'], f'Source subject mismatch: {index}')
                event_index = match['event_index_zero_based']
                require(type(event_index) is int and event_index in allowed_events,
                        f'Source fixation is not eligible: {index}')
                event = events[event_index]
                latency = float(event['latency'])
                start, end = int(latency-1), int(latency+499)
                require(event_index+1 < len(events) and float(events[event_index+1]['latency']) > latency,
                        f'Next-event condition failed: {index}')
                require(start == match['start_sample_zero_based'] and end == match['end_sample_exclusive']
                        and 0 <= start < end <= data.shape[1] and end-start == 500,
                        f'MAT interval mismatch: {index}')
                xy = [float(event['fix_avgpos_x']), float(event['fix_avgpos_y'])]
                require(np.array_equal(xy, labels[index, 1:]) and np.array_equal(xy, match['source_xy']),
                        f'MAT event coordinates differ: {index}')
                window = np.asarray(data[:129, start:end].T, dtype=np.float64)
                require(np.array_equal(window, eeg[index]), f'MAT/NPZ waveform differs: {index}')
                checked_windows += 1
            del source, data, events
        after = path.stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                f'Source changed during verification: {recording}')
        progress('independent_source_verified', processed=ordinal+1, total=len(records),
                 recording=recording, retained_matches=len(matches))
    return {'source_files_hashed': len(records), 'source_window_matches_rechecked': checked_windows,
            'source_values_verified': verify_values, 'source_sha256': source_hashes}


def validate(archive, artifacts_dir, source_root, verify_source_values=True):
    started = time.monotonic()
    before = archive.stat()
    manifest_path = artifacts_dir / 'split_manifest.json'
    mapping_path = artifacts_dir / 'sample_source_mapping.json'
    records_path = artifacts_dir / 'source_records.json'
    indices_path = artifacts_dir / 'split_indices.npz'
    identity_path = artifacts_dir / 'source_identity_evidence.json'
    certificate_path = artifacts_dir / 'deduplication_certificate.json'
    manifest, mapping, source_records = (read_json(p) for p in (manifest_path, mapping_path, records_path))
    bound_artifacts = manifest['policy']['input_artifact_sha256']
    required_bound = {'sample_source_mapping.json', 'source_records.json', 'overlap_window_edges.npz',
                      'overlap_summary.json', 'source_identity_evidence.json'}
    require(required_bound <= bound_artifacts.keys(), 'Required proof artifact missing from policy binding')
    require(all(Path(name).name == name for name in bound_artifacts), 'Unsafe proof artifact path')
    input_paths = tuple({p.name: p for p in
        (manifest_path, mapping_path, records_path, indices_path, identity_path, certificate_path,
         *(artifacts_dir / name for name in bound_artifacts))}.values())
    artifact_hashes = {p.name: sha256_file(p) for p in input_paths}
    for name, expected_hash in bound_artifacts.items():
        require(artifact_hashes[name] == expected_hash, f'Policy proof artifact hash mismatch: {name}')
    code_path = Path(__file__).resolve()
    code_hash = sha256_file(code_path)
    code_bound = {'clean_split.py': manifest['policy']['code_sha256'],
                  'deduplicate.py': manifest['policy']['deduplication_code_sha256']}
    for name, expected_hash in code_bound.items():
        require(sha256_file(code_path.with_name(name)) == expected_hash, f'Builder code changed: {name}')
    identity = read_json(identity_path)
    require(identity['source_records_sha256'] == artifact_hashes[records_path.name],
            'Source identity evidence is bound to a stale source inventory')
    record_hashes = {r['recording_id']: r['sha256'] for r in source_records['records']}
    for record_evidence in identity['recording_evidence']:
        require(record_evidence['source_sha256'] == record_hashes.get(record_evidence['recording_id']),
                'Source identity evidence recording hash mismatch')
    emit('independent_archive_sha256_started')
    archive_sha = sha256_file(archive)
    require(archive_sha == manifest['policy']['archive_sha256'] == mapping['summary']['archive_sha256']
            == source_records['summary']['archive_sha256'] == identity['archive_sha256'],
            'Archive identity binding mismatch')
    eeg, labels, schema = open_npz(archive)
    with np.load(indices_path, allow_pickle=False) as stored:
        index_arrays = {key: stored[key] for key in stored.files}
    expected, matches, subjects, components = verify_manifest(
        manifest, mapping, labels, index_arrays, source_records['records'], identity['quarantine_recording_ids'])
    require(all(expected[s] for s in SPLITS), 'An evaluation split is empty')
    with np.load(artifacts_dir / 'overlap_window_edges.npz', allow_pickle=False) as edge_file:
        certificate_check = verify_deduplication_certificate(
            manifest, read_json(certificate_path), edge_file['left_index'], edge_file['right_index'])
    intervals = verify_intervals(matches)
    retained = sorted(i for role in SPLITS for i in expected[role])
    overlap = verify_unique_timevectors(eeg, retained)
    source_check = verify_sources(source_root, source_records['records'], matches, eeg, labels,
                                  verify_values=verify_source_values)
    after = archive.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            'NPZ changed during independent verification')
    require(artifact_hashes == {p.name: sha256_file(p) for p in input_paths},
            'Input artifacts changed during verification')
    require(code_hash == sha256_file(code_path), 'Validator code changed during verification')
    for name, expected_hash in code_bound.items():
        require(sha256_file(code_path.with_name(name)) == expected_hash, f'Builder code changed during validation: {name}')
    return {'status': 'passed' if verify_source_values else 'partial_source_values_skipped',
            'accepted_for_training': bool(verify_source_values),
            'exact_split_status': 'unverified', 'archive_sha256': archive_sha,
            'archive_schema': schema, 'input_artifact_sha256': artifact_hashes,
            'validator_code_sha256': code_hash, 'builder_code_sha256': code_bound,
            'runtime_versions': {'python': platform.python_version(), 'numpy': np.__version__,
                                 'scipy': scipy.__version__},
            'sample_counts': {key: len(value) for key, value in expected.items()},
            'subject_counts': {key: len(value) for key, value in subjects.items()},
            'subject_count_interpretation': 'candidate identity labels, not verified counts of distinct physical persons',
            'validation_scope': 'A0 data and single published subject assignment verified; '
                                'support/query design not yet validated',
            'identity_policy': 'strict single published identity per retained sample; '
                               'conservative source aliases grouped before exclusions',
            'require_unambiguous_subject_identity': True,
            'quarantined_recording_count': len(identity['quarantine_recording_ids']),
            'component_counts': {key: len(value) for key, value in components.items()},
            'subject_intersection_count': 0, 'component_intersection_count': 0,
            'source_intervals_checked': intervals, 'overlap_check': overlap,
            'deduplication_certificate_check': certificate_check,
            'source_check': source_check, 'elapsed_seconds': round(time.monotonic()-started, 2)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--artifacts-dir', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--verify-source-values', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    try:
        result = validate(args.archive, args.artifacts_dir, args.source_root, args.verify_source_values)
    except Exception as error:
        result = {'status': 'failed', 'accepted_for_training': False, 'exact_split_status': 'unverified',
                  'error_type': type(error).__name__, 'error': str(error)}
        write_json(args.artifacts_dir / 'validation.json', result)
        emit('independent_validation_failed', **result)
        raise
    write_json(args.artifacts_dir / 'validation.json', result)
    emit('independent_validation_complete', **{key: result[key] for key in
         ('status', 'accepted_for_training', 'exact_split_status', 'sample_counts', 'subject_counts',
          'component_counts', 'quarantined_recording_count', 'overlap_check', 'elapsed_seconds')})


if __name__ == '__main__':
    main()
