"""Independently validate the metadata-only internal C generator split.

Only published A0 metadata and index NPZ files are read. This module does not
import the split builder, EEG loaders, model code or normalization code. The
only output is a new validation.json after every check passes. Existing A0
signal-level evidence is verified by its metadata hashes, not rerun.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
A0 = ROOT / 'artifacts/a0_20261022'
DEFAULT_OUTPUT = ROOT / 'artifacts/c_generator_split_v1'
ROLES = ('train', 'validation', 'test')
FRACTIONS = {'train': .70, 'validation': .15, 'test': .15}
SUBJECTS = frozenset(('EP10 EP12 EP14 EP18 EP23 EP24 EP26 EP28 EP35 EP37 '
                      'EP39 EP41 EP46 EP49 EP54 EP56 EP57 EP58 EP59 EP61').split())
# Independently transcribed from the frozen published Dots protocol. No import
# or execution of the builder or B+ position-mapping helper is used.
POSITIONS = (
    (400, 300), (650, 500), (400, 100), (100, 450), (700, 450),
    (100, 500), (200, 350), (300, 400), (100, 150), (150, 500),
    (150, 100), (700, 100), (300, 200), (100, 100), (700, 500),
    (500, 400), (600, 250), (650, 100), (400, 300), (200, 250),
    (400, 500), (700, 150), (500, 200), (100, 300), (700, 300),
    (600, 350), (400, 300),
)
FIELDS = (
    'sample_index', 'inner_split', 'subject_id', 'component_id', 'recording_id',
    'physical_recording_id', 'block_event_index', 'block_rank',
    'presentation_event_index', 'fixation_event_index', 'start_sample',
    'end_sample', 'nominal_x', 'nominal_y', 'group_id',
)
_HASH_CACHE: dict[Path, str] = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    path = path.resolve()
    require(path.is_file(), f'Missing bound file: {path}')
    require(path.stat().st_size <= 64 * 1024 * 1024,
            f'Refusing non-metadata-sized input: {path}')
    if path not in _HASH_CACHE:
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(chunk)
        _HASH_CACHE[path] = h.hexdigest()
    return _HASH_CACHE[path]


def project_path(relative):
    require(isinstance(relative, str) and relative and '\\' not in relative,
            'Expected a project-relative POSIX path')
    value = Path(relative)
    require(not value.is_absolute() and '..' not in value.parts,
            f'Unsafe bound path: {relative}')
    result = (ROOT / value).resolve()
    require(result.is_relative_to(ROOT), f'Bound path escapes project: {relative}')
    require(result.suffix in {'.json', '.py', '.npz', '.csv'},
            f'Unexpected metadata/source input: {relative}')
    if result.suffix == '.npz':
        require(result in {A0 / 'split_indices.npz', A0 / 'overlap_window_edges.npz',
                           A0 / 'overlap_shared_intervals.npz'},
                'Only A0 metadata index/edge NPZ inputs may be hashed')
    return result


def integer(value, label):
    require(not isinstance(value, bool), f'{label}: boolean is not an integer')
    if isinstance(value, str):
        require(re.fullmatch(r'0|[1-9][0-9]*', value) is not None,
                f'{label}: invalid nonnegative integer')
        return int(value)
    require(type(value) is int and value >= 0, f'{label}: invalid integer')
    return value


def indexed(rows, label):
    result = {}
    for row in rows:
        index = integer(row.get('sample_index'), label)
        require(index not in result, f'{label}: duplicate sample {index}')
        result[index] = row
    return result


def canonical_sources(records, identity):
    """Union RAW names, exact source bytes and audited exact continuous EEG."""
    parents = {name: name for name in records}

    def find(name):
        require(name in parents, f'Unknown recording in alias evidence: {name}')
        while parents[name] != name:
            parents[name] = parents[parents[name]]
            name = parents[name]
        return name

    def union(a, b):
        x, y = sorted((find(a), find(b)))
        parents[y] = x

    seen = {}
    for rid, record in sorted(records.items()):
        comment = record.get('original_file_comments', '')
        # A RAW basename contains subject, date and acquisition time. Paths
        # can differ across acquisition/export hosts; those are not new data.
        match = re.search(r'\b(EP\d+)\s+(\d{8})\s+(\d{7})\.RAW\b', comment, re.I)
        require(match is not None, f'Unparseable original RAW provenance: {rid}')
        raw = tuple(x.upper() for x in match.groups())
        for key in (('raw', raw), ('source_sha256', record.get('sha256'))):
            require(key[1], f'Missing physical-source provenance: {rid}')
            if key in seen:
                union(rid, seen[key])
            seen[key] = rid
    for evidence in identity['recording_evidence']:
        rid = evidence['recording_id']
        require(rid in records and evidence['source_sha256'] == records[rid]['sha256'],
                f'Identity evidence source hash differs: {rid}')
        shape = tuple(evidence['shape_channels_time'])
        key = ('eeg129', evidence['eeg129_sha256'], shape)
        if key in seen:
            union(rid, seen[key])
        seen[key] = rid
    for pair in identity['pair_evidence']:
        if pair.get('full_eeg129_exact_equal'):
            require(pair['left_eeg129_sha256'] == pair['right_eeg129_sha256']
                    and pair['left_shape'] == pair['right_shape'],
                    'Contradictory exact-EEG identity evidence')
            union(pair['left_recording_id'], pair['right_recording_id'])
    return {rid: find(rid) for rid in records}


def source_metadata(match):
    """Select source/event metadata only; measured source_xy is never used."""
    rid = match['recording_id']
    values = tuple(integer(match.get(name), name) for name in (
        'block_on_event_index_zero_based', 'event_index_zero_based',
        'start_sample_zero_based', 'end_sample_exclusive'))
    numeric = match.get('preceding_numeric_event')
    require(isinstance(numeric, dict), 'Missing numeric presentation provenance')
    event = integer(numeric.get('event_index_zero_based'), 'presentation event')
    code = integer(numeric.get('type'), 'presentation code')
    return (rid, *values, event, code)


def nominal_position(code, rank):
    if code == 41:
        return None
    normal = rank in (1, 2, 5)
    first = 101 if normal else 1
    require(first <= code <= first + 26, 'DOTS code/block incompatibility')
    return POSITIONS[code - first]


def verify_hashes(output, build):
    inputs = build.get('input_sha256')
    require(isinstance(inputs, dict) and inputs, 'Missing input hash bindings')
    for relative, expected in inputs.items():
        require(digest(project_path(relative)) == expected,
                f'Input hash mismatch: {relative}')
    certificate = read_json(A0 / 'validation.json')
    require(certificate.get('status') == 'passed'
            and certificate.get('accepted_for_training') is True,
            'Original outer split lacks its passed validation certificate')
    require('artifacts/a0_20261022/validation.json' in inputs,
            'Builder must bind original validation certificate')
    for filename, expected in certificate['input_artifact_sha256'].items():
        path = A0 / filename
        require(path.resolve().parent == A0.resolve(), 'Unsafe original input name')
        relative = path.relative_to(ROOT).as_posix()
        require(inputs.get(relative) == expected and digest(path) == expected,
                f'Original verified input not preserved: {filename}')
    outputs = build.get('output_sha256')
    required = {'assignments.csv', 'indices.npz', 'coverage.json', 'summary.json'}
    require(isinstance(outputs, dict) and required <= outputs.keys(),
            'Missing output hash bindings')
    require(not {'build_manifest.json', 'validation.json'}.intersection(outputs),
            'Manifest/validation must not contain circular output hash bindings')
    for filename, expected in outputs.items():
        require(Path(filename).name == filename and filename in required,
                'Unexpected output bound by builder')
        require(digest(output / filename) == expected, f'Output hash mismatch: {filename}')
    builder = ROOT / 'scripts/data/c_00a_build_generator_split.py'
    require(build.get('builder_sha256') == digest(builder), 'Builder source hash differs')
    require(isinstance(build.get('policy'), dict), 'Missing explicit split policy')
    return certificate


def validate(output):
    output = output.resolve()
    require(output == DEFAULT_OUTPUT.resolve(), 'Only the new C split directory is writable')
    require(not (output / 'validation.json').exists(),
            'validation.json already exists; refusing to overwrite frozen validation')
    build = read_json(output / 'build_manifest.json')
    certificate = verify_hashes(output, build)
    manifest = read_json(A0 / 'split_manifest.json')
    mapping = read_json(A0 / 'sample_source_mapping.json')
    sources = read_json(A0 / 'source_records.json')
    identity = read_json(A0 / 'source_identity_evidence.json')
    require(identity['source_records_sha256'] == digest(A0 / 'source_records.json'),
            'Source identity evidence not bound to original source inventory')
    require(manifest['policy']['protocol_id'] == 'eegvit_subject_disjoint_identity_only_v2'
            and manifest['policy']['require_unambiguous_subject_identity'] is True,
            'Unexpected outer source-identity policy')
    archive_hashes = {certificate['archive_sha256'], mapping['summary']['archive_sha256'],
                      sources['summary']['archive_sha256'], identity['archive_sha256'],
                      manifest['policy']['archive_sha256']}
    require(len(archive_hashes) == 1, 'Metadata archive identities differ')
    original = indexed(manifest['samples'], 'outer manifest')
    mapped = indexed(mapping['samples'], 'source mapping')
    require(set(original) == set(mapped) == set(range(21464)),
            'Original metadata sample coverage changed')
    train = {i: row for i, row in original.items()
             if row.get('status') == 'retained' and row.get('split') == 'train'}
    require(len(train) == 13793 and {r['subject_id'] for r in train.values()} == SUBJECTS,
            'Expected precisely 13,793 windows from the 20 outer-train labels')
    with np.load(A0 / 'split_indices.npz', allow_pickle=False) as saved:
        require(set(map(int, saved['train'])) == set(train)
                and len(saved['train']) == len(train), 'Outer train index array differs')
        for role in ('validation', 'test', 'excluded'):
            require(not set(map(int, saved[role])).intersection(train),
                    f'Original {role} contaminated generator universe')
    records = {row['recording_id']: row for row in sources['records']}
    require(len(records) == len(sources['records']) == 177, 'Source inventory changed')
    physical = canonical_sources(records, identity)
    quarantined = set(identity['quarantine_recording_ids'])
    blocks = defaultdict(set)
    for sample in mapped.values():
        for match in sample['matches']:
            rid, block, *_ = source_metadata(match)
            require(rid in records, 'Source match references unknown recording')
            blocks[rid].add(block)
    ranks = {(rid, block): rank for rid, values in blocks.items()
             for rank, block in enumerate(sorted(values), 1)}

    with (output / 'assignments.csv').open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == list(FIELDS), 'Assignment column schema differs')
        assignments = indexed(list(reader), 'assignments')
    require(set(assignments) == set(train), 'Assignments omit/add original outer-train rows')
    by_role = {role: set() for role in ROLES}
    subject_counts, cell_counts, unknown_counts = Counter(), Counter(), Counter()
    cell_blocks = defaultdict(set)
    universe_cells, universe_blocks = Counter(), defaultdict(set)
    key_roles = {name: defaultdict(set) for name in ('block', 'presentation', 'fixation', 'group')}
    block_groups = defaultdict(set)
    event_groups = {name: defaultdict(set) for name in ('presentation', 'fixation')}
    intervals = defaultdict(list)
    observed_physical = set()
    for index, row in assignments.items():
        before, mapped_row = train[index], mapped[index]
        role, subject = row['inner_split'], row['subject_id']
        require(role in ROLES, 'Unknown internal role')
        require(subject == before['subject_id'] and subject in SUBJECTS
                and row['component_id'] == str(before['component_id']),
                f'Original identity/component changed: {index}')
        require(before['candidate_subject_ids'] == [subject]
                and manifest['policy']['subject_to_split'][subject] == 'train',
                f'Original subject identity is not unambiguous train: {index}')
        require(before['stored_label_id'] == mapped_row['stored_label_id'],
                f'Original stored-label metadata changed: {index}')
        matches = mapped_row['matches']
        require(matches and len(matches) == before['source_match_count'] == 1,
                f'Unexpected source-match count: {index}')
        metadata = source_metadata(before['source_match'])
        require(metadata == source_metadata(matches[0]), f'Original source match differs: {index}')
        rid, block, fixation, start, end, presentation, code = metadata
        require(rid not in quarantined and records[rid]['subject_id'] == subject
                and matches[0]['subject_id'] == subject
                and before['source_match']['subject_id'] == subject
                and set(records[rid]['comment_subject_ids']) <= {subject},
                f'Quarantined or ambiguous source recording: {index}')
        require(end - start == 500 and end <= records[rid]['shape_channels_time'][1],
                f'Invalid source interval: {index}')
        require(len(blocks[rid]) == 5, f'Source recording lacks five DOTS blocks: {rid}')
        physical_id, rank = physical[rid], ranks[(rid, block)]
        require(row['recording_id'] == rid and row['physical_recording_id'] == physical_id,
                f'Recording/physical alias representative differs: {index}')
        expected = {'block_event_index': block, 'block_rank': rank,
                    'presentation_event_index': presentation, 'fixation_event_index': fixation,
                    'start_sample': start, 'end_sample': end}
        require(all(integer(row[key], key) == value for key, value in expected.items()),
                f'Original event/interval metadata changed: {index}')
        position = nominal_position(code, rank)
        if position is None:
            require(row['nominal_x'] == row['nominal_y'] == '',
                    f'Stimulus-off window was assigned a target: {index}')
            unknown_counts[role] += 1
        else:
            require((integer(row['nominal_x'], 'nominal_x'),
                     integer(row['nominal_y'], 'nominal_y')) == position,
                    f'Nominal protocol position differs: {index}')
            cell = (subject, position)
            universe_cells[cell] += 1
            universe_blocks[cell].add((physical_id, block))
            cell_counts[(role, *cell)] += 1
            cell_blocks[(role, *cell)].add((physical_id, block))
        by_role[role].add(index)
        subject_counts[(role, subject)] += 1
        observed_physical.add(physical_id)
        require(row['group_id'], f'Empty atomic group: {index}')
        keys = {'block': (physical_id, block), 'presentation': (physical_id, presentation),
                'fixation': (physical_id, fixation), 'group': row['group_id']}
        for name, key in keys.items():
            key_roles[name][key].add(role)
            if name in event_groups:
                event_groups[name][key].add(row['group_id'])
        block_groups[(physical_id, block)].add(row['group_id'])
        for match in matches:
            mrid, _, _, mstart, mend, _, _ = source_metadata(match)
            intervals[physical[mrid]].append((mstart, mend, index, role))

    require(sum(unknown_counts.values()) == 97, 'Stimulus-off count changed')
    require(len(set(POSITIONS)) == 25 and len(universe_cells) == 20 * 25,
            'Expected all 20 subjects by 25 nominal positions')
    for name, values in key_roles.items():
        require(all(len(roles) == 1 for roles in values.values()),
                f'{name} crosses internal partitions')
    require(all(len(groups) == 1 for groups in block_groups.values()),
            'A whole physical DOTS block was assigned multiple group IDs')
    require(all(len(groups) == 1 for values in event_groups.values() for groups in values.values()),
            'Shared physical presentation/fixation events lack one joint atomic group')
    overlapping_pairs = 0
    for rid, values in intervals.items():
        active = []
        for start, end, index, role in sorted(set(values)):
            active = [v for v in active if v[0] > start]
            for other_end, other_index, other_role in active:
                if other_index != index:
                    overlapping_pairs += 1
                    require(other_role == role, f'RAW interval leakage in {rid}')
                    require(assignments[other_index]['group_id'] == assignments[index]['group_id'],
                            'Overlapping RAW windows lack one joint atomic group')
            active.append((end, index, role))
    # The original certified retained universe has no shared RAW intervals;
    # this independently reconstructed metadata check must preserve that fact.
    require(overlapping_pairs == 0, 'Retained source intervals contradict A0 certificate')
    with np.load(output / 'indices.npz', allow_pickle=False) as saved:
        require(set(saved.files) == set(ROLES), 'Unexpected internal index arrays')
        for role in ROLES:
            array = saved[role]
            require(array.ndim == 1 and array.dtype == np.dtype('int64')
                    and len(array) == len(by_role[role])
                    and np.array_equal(array, np.asarray(sorted(by_role[role]), dtype=np.int64)),
                    f'Internal {role} indices disagree with CSV or sorted int64 schema')
    require(set.union(*by_role.values()) == set(train)
            and sum(map(len, by_role.values())) == len(train), 'Internal index accounting failed')

    max_cell_deviation = 0.0
    max_subject_deviation = 0.0
    for subject in sorted(SUBJECTS):
        total = sum(subject_counts[(role, subject)] for role in ROLES)
        for role in ROLES:
            count = subject_counts[(role, subject)]
            deviation = abs(count / total - FRACTIONS[role])
            max_subject_deviation = max(max_subject_deviation, deviation)
            require(count > 0 and deviation <= .03 + 1e-12,
                    f'Subject balance exceeds 3 percentage points: {subject}/{role}')
            for position in sorted(set(POSITIONS)):
                cell_total = universe_cells[(subject, position)]
                cell_count = cell_counts[(role, subject, position)]
                require(cell_count >= 2 and len(cell_blocks[(role, subject, position)]) >= 2,
                        f'Known cell needs two windows and distinct blocks: {subject}/{position}/{role}')
                error = abs(cell_count - FRACTIONS[role] * cell_total)
                require(error <= max(.10 * cell_total, 1) + 1e-12,
                        f'Cell proportion tolerance failed: {subject}/{position}/{role}')
                max_cell_deviation = max(max_cell_deviation, error / cell_total)

    result = {
        'schema_version': 1, 'status': 'passed',
        'accepted_for_generator_training': True,
        'validated_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Independent metadata-only validation of the C generator internal split',
        'outer_protocol_id': manifest['policy']['protocol_id'],
        'universe_count': len(train), 'excluded_from_outer_train_count': 0,
        'split_counts': {r: len(by_role[r]) for r in ROLES},
        'subject_count': len(SUBJECTS), 'identity_component_count': len({r['component_id'] for r in train.values()}),
        'subject_count_interpretation': 'Published identity labels, not verified distinct biological persons',
        'known_position_count': len(set(POSITIONS)), 'known_subject_position_cells': len(universe_cells),
        'known_cells_in_each_partition': {r: sum(cell_counts[(r, s, p)] > 0 for s, p in universe_cells)
                                          for r in ROLES},
        'minimum_known_cell_windows': {r: min(cell_counts[(r, s, p)] for s, p in universe_cells)
                                      for r in ROLES},
        'minimum_known_cell_distinct_blocks': {r: min(len(cell_blocks[(r, s, p)]) for s, p in universe_cells)
                                              for r in ROLES},
        'minimum_universe_cell_distinct_blocks': min(map(len, universe_blocks.values())),
        'stimulus_off_count': sum(unknown_counts.values()),
        'stimulus_off_split_counts': {r: unknown_counts[r] for r in ROLES},
        'physical_recording_count': len(observed_physical),
        'whole_block_count': len(key_roles['block']), 'atomic_group_count': len(key_roles['group']),
        'cross_partition_block_presentation_fixation_group_counts': {k: 0 for k in key_roles},
        'overlapping_retained_raw_interval_pairs': overlapping_pairs,
        'subject_split_counts': {s: {r: subject_counts[(r, s)] for r in ROLES} for s in sorted(SUBJECTS)},
        'target_fractions': FRACTIONS,
        'maximum_subject_fraction_absolute_deviation': max_subject_deviation,
        'maximum_known_cell_fraction_absolute_deviation': max_cell_deviation,
        'tolerance': {'subject_fraction': .03, 'cell_fraction': .10, 'cell_absolute_count_floor': 1},
        'build_manifest_sha256': digest(output / 'build_manifest.json'),
        'builder_sha256': build['builder_sha256'], 'validator_sha256': digest(Path(__file__)),
        'input_sha256': build['input_sha256'], 'output_sha256': build['output_sha256'],
        'original_validation_sha256': digest(A0 / 'validation.json'),
        'signal_validation_reused': 'Original passed A0 certificate; no signal-value audit rerun',
        'alias_evidence_scope': identity['coverage'],
        'stimulus_protocol_assumption': 'Published 27-event sequence with 25 unique positions; acquisition software version per recording remains unverified',
        'within_recording_split': True, 'subject_disjoint_internal_split': False,
        'eeg_arrays_opened': False, 'measured_gaze_used': False,
        'models_loaded': False, 'training_started': False, 'normalization_fitted': False,
    }
    # Rehash every bound file at the end to detect changes during validation.
    expected_hashes = dict(_HASH_CACHE)
    _HASH_CACHE.clear()
    require(all(digest(path) == value for path, value in expected_hashes.items()),
            'An input, output or source changed during independent validation')
    with (output / 'validation.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = validate(args.output)
    print(json.dumps({'status': result['status'], 'split_counts': result['split_counts'],
                      'minimum_known_cell_distinct_blocks': result['minimum_known_cell_distinct_blocks'],
                      'validation_path': str(args.output.resolve() / 'validation.json')}, indent=2))


if __name__ == '__main__':
    main()
