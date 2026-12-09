"""Build only the metadata-based internal generator split within frozen outer Train.

No EEG, measured-gaze arrays, models, normalization or training are accessed.
Whole DOTS blocks are atomic. Nominal protocol locations stratify the split;
they do not replace the continuous gaze condition in future experiments.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from eeg_gaze.research_bplus_sampling import (  # noqa: E402
    STIMULUS_PROTOCOL_ASSUMPTION, STIMULUS_PROTOCOL_URL, _TARGETS,
    _source_metadata, _stimulus_position,
)

A0 = ROOT / 'artifacts/a0_20261022'
OUT = ROOT / 'artifacts/c_generator_split_v1'
ROLES = ('train', 'validation', 'test')
RATIOS = (0.70, 0.15, 0.15)
SEED = 20261103
RAW = re.compile(r'\b(EP\d+)\s+(\d{8})\s+(\d{7})\.RAW\b', re.I)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode('utf-8')


class Union:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def find(self, k):
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def inputs():
    validation = read(A0 / 'validation.json')
    assert validation['status'] == 'passed' and validation['accepted_for_training']
    binding = {}
    for name, digest in validation['input_artifact_sha256'].items():
        path = A0 / name
        assert sha(path) == digest, f'Frozen A0 input changed: {name}'
        binding[path.relative_to(ROOT).as_posix()] = digest
    for path in (A0 / 'validation.json', ROOT / 'src/eeg_gaze/research_bplus_sampling.py'):
        binding[path.relative_to(ROOT).as_posix()] = sha(path)
    manifest = read(A0 / 'split_manifest.json')
    mapping = read(A0 / 'sample_source_mapping.json')
    records = read(A0 / 'source_records.json')['records']
    identity = read(A0 / 'source_identity_evidence.json')
    rows = [r for r in manifest['samples'] if r['status'] == 'retained' and r['split'] == 'train']
    assert len(rows) == 13793 and len({r['subject_id'] for r in rows}) == 20
    assert all(r['source_match_count'] == 1 for r in rows), 'Re-audit ambiguous provenance before splitting'
    with np.load(A0 / 'split_indices.npz', allow_pickle=False) as z:
        assert set(z['train'].tolist()) == {r['sample_index'] for r in rows}
    return validation, binding, rows, mapping, records, identity


def grouped_rows(rows, mapping, records, identity):
    by_record = {r['recording_id']: r for r in records}
    physical = Union(by_record)
    tokens = {}
    for rid, record in sorted(by_record.items()):
        raw = RAW.findall(record['original_file_comments'])
        assert len(raw) == 1, f'Unknown RAW identity: {rid}'
        values = [('raw', tuple(v.upper() for v in raw[0])), ('file_sha256', record['sha256'])]
        for token in values:
            if token in tokens:
                physical.join(rid, tokens[token])
            else:
                tokens[token] = rid
    for pair in identity['pair_evidence']:
        if pair['full_eeg129_exact_equal']:
            physical.join(pair['left_recording_id'], pair['right_recording_id'])
    canonical = {rid: physical.find(rid) for rid in by_record}
    # All mapped events, including upstream-excluded rows, establish true block rank.
    blocks = defaultdict(set)
    source_by_index = {}
    for row in mapping['samples']:
        source_by_index[row['sample_index']] = row
        for match in row['matches']:
            blocks[match['recording_id']].add(match['block_on_event_index_zero_based'])
    assert all(len(v) == 5 for v in blocks.values())
    ranks = {(rid, block): rank + 1 for rid, values in blocks.items()
             for rank, block in enumerate(sorted(values))}
    prepared = []
    for row in rows:
        original = source_by_index[row['sample_index']]
        assert len(original['matches']) == 1 and row['source_match'] == original['matches'][0]
        rid, block, event, start, end, presentation, code = _source_metadata(row)
        assert rid not in identity['quarantine_recording_ids']
        rank = ranks[rid, block]
        position = _stimulus_position(code, rank)
        prepared.append({
            'sample_index': row['sample_index'], 'subject_id': row['subject_id'],
            'component_id': row['component_id'], 'recording_id': rid,
            'physical_recording_id': canonical[rid], 'block_event_index': block,
            'block_rank': rank, 'presentation_event_index': presentation,
            'fixation_event_index': event, 'start_sample': start, 'end_sample': end,
            'nominal_x': '' if position is None else position[0],
            'nominal_y': '' if position is None else position[1],
        })
    key = lambda r: (r['physical_recording_id'], r['block_event_index'])
    group_union = Union({key(r) for r in prepared})
    presentations, events, intervals = {}, {}, defaultdict(list)
    for row in prepared:
        for field, lookup in (('presentation_event_index', presentations), ('fixation_event_index', events)):
            token = row['physical_recording_id'], row[field]
            if token in lookup:
                group_union.join(key(row), lookup[token])
            lookup[token] = key(row)
        intervals[row['physical_recording_id']].append((row['start_sample'], row['end_sample'], key(row)))
    for spans in intervals.values():
        anchor, right = None, -1
        for start, end, block in sorted(spans):
            if start < right:
                group_union.join(block, anchor)
                right = max(right, end)
            else:
                anchor, right = block, end
    group_names = {k: f'block_group_{i:04d}' for i, k in enumerate(sorted({group_union.find(key(r)) for r in prepared}))}
    groups = defaultdict(list)
    for row in prepared:
        row['group_id'] = group_names[group_union.find(key(row))]
        groups[row['group_id']].append(row)
    assert all(len({r['component_id'] for r in rs}) == 1 for rs in groups.values())
    return prepared, groups, canonical


def allocate(group_names, groups):
    """Constrained metadata allocation; no physiological or model-based selection."""
    features = defaultdict(Counter)
    for j, name in enumerate(group_names):
        for r in groups[name]:
            sid = r['subject_id']
            features['total', sid][j] += 1
            features['rank', sid, r['block_rank']][j] += 1
            features['record', sid, r['recording_id']][j] += 1
            if r['nominal_x'] == '':
                features['off', sid][j] += 1
            else:
                features['position', sid, r['nominal_x'], r['nominal_y']][j] += 1
    n_binary = 3 * len(group_names)
    terms = [(feature, role) for feature in sorted(features) for role in range(3)]
    n_vars = n_binary + len(terms)
    cost = np.zeros(n_vars)
    lower = np.zeros(n_vars)
    upper = np.full(n_vars, np.inf)
    upper[:n_binary] = 1
    integrality = np.zeros(n_vars, dtype=np.int32)
    integrality[:n_binary] = 1
    matrix_rows, matrix_cols, matrix_data, lo, hi = [], [], [], [], []

    def constraint(coefficients, lb=-np.inf, ub=np.inf):
        k = len(lo)
        for col, val in coefficients.items():
            matrix_rows.append(k); matrix_cols.append(col); matrix_data.append(val)
        lo.append(lb); hi.append(ub)

    for j, name in enumerate(group_names):
        constraint({3 * j + p: 1 for p in range(3)}, 1, 1)
        for p, role in enumerate(ROLES):
            tie = int.from_bytes(hashlib.sha256(f'{SEED}|{name}|{role}'.encode()).digest()[:8], 'big') / 2**64
            cost[3 * j + p] = tie * 1e-6
    weights = {'position': 1.0, 'total': 5.0, 'off': 0.10, 'rank': 0.15, 'record': 0.10}
    for k, (feature, role) in enumerate(terms):
        values = features[feature]
        total = sum(values.values())
        target = total * RATIOS[role]
        coefficients = {3 * j + role: count for j, count in values.items()}
        deviation = n_binary + k
        cost[deviation] = weights[feature[0]] / total
        constraint({**coefficients, deviation: -1}, ub=target)
        constraint({**coefficients, deviation: 1}, lb=target)
        if feature[0] == 'position':
            tolerance = max(1.0, 0.10 * total)
            constraint(coefficients, max(2, target - tolerance), target + tolerance)
            constraint({3 * j + role: 1 for j in values}, lb=2)
        elif feature[0] == 'total':
            constraint(coefficients, target - 0.03 * total, target + 0.03 * total)
    matrix = coo_matrix((matrix_data, (matrix_rows, matrix_cols)), shape=(len(lo), n_vars)).tocsc()
    result = milp(cost, integrality=integrality, bounds=Bounds(lower, upper),
                  constraints=LinearConstraint(matrix, np.asarray(lo), np.asarray(hi)),
                  options={'time_limit': 12.0, 'mip_rel_gap': 0.02, 'presolve': True})
    assert result.x is not None, f'No feasible whole-block split: {result.message}'
    x = np.rint(result.x[:n_binary]).astype(int)
    assert np.max(np.abs(x - result.x[:n_binary])) < 1e-5
    # Explicitly verify the rounded, committed solution against every hard allocation bound.
    check = result.x.copy(); check[:n_binary] = x
    actual = matrix @ check
    assert np.all(actual >= np.asarray(lo) - 1e-6) and np.all(actual <= np.asarray(hi) + 1e-6)
    assignments = {}
    for j, name in enumerate(group_names):
        assert x[3*j:3*j+3].sum() == 1
        assignments[name] = ROLES[int(np.argmax(x[3*j:3*j+3]))]
    diagnostics = {'status': int(result.status), 'message': result.message,
                   'objective': float(result.fun), 'mip_gap': float(result.mip_gap),
                   'optimality_claimed': result.status == 0 and float(result.mip_gap) == 0.0}
    return assignments, diagnostics


def main():
    assert not OUT.exists(), 'Output already exists; validate it rather than silently replacing a frozen split'
    validation, binding, rows, mapping, records, identity = inputs()
    prepared, groups, canonical = grouped_rows(rows, mapping, records, identity)
    components = defaultdict(list)
    for name, rs in groups.items():
        components[rs[0]['component_id']].append(name)
    assignments, diagnostics = {}, {}
    for component, names in sorted(components.items()):
        part, info = allocate(sorted(names), groups)
        assignments.update(part); diagnostics[component] = info
        print(f'{component}: {len(names)} whole-block groups allocated; solver status={info["status"]}; gap={info["mip_gap"]:.4f}', flush=True)
    for row in prepared:
        row['inner_split'] = assignments[row['group_id']]
    prepared.sort(key=lambda r: r['sample_index'])
    subject_ids = sorted({r['subject_id'] for r in prepared})
    expected_positions = sorted(set(_TARGETS))
    coverage = []
    for sid in subject_ids:
        for position in [*expected_positions, None]:
            selected = [r for r in prepared if r['subject_id'] == sid and
                        ((r['nominal_x'] == '' and position is None) or
                         (position is not None and (r['nominal_x'], r['nominal_y']) == position))]
            counts = {p: sum(r['inner_split'] == p for r in selected) for p in ROLES}
            group_counts = {p: len({r['group_id'] for r in selected if r['inner_split'] == p}) for p in ROLES}
            if position is not None:
                assert min(group_counts.values()) >= 2
                for p, ratio in zip(ROLES, RATIOS):
                    assert abs(counts[p] - ratio * len(selected)) <= max(1, .10 * len(selected)) + 1e-6
            coverage.append({'subject_id': sid, 'nominal_position': position,
                             'stratum': 'stimulus_off' if position is None else 'nominal_position',
                             'total': len(selected), 'counts': counts,
                             'independent_block_group_counts': group_counts,
                             'fractions': {p: counts[p] / len(selected) if selected else None for p in ROLES}})
    counts = Counter(r['inner_split'] for r in prepared)
    subject_counts = {sid: dict(Counter(r['inner_split'] for r in prepared if r['subject_id'] == sid)) for sid in subject_ids}
    for sc in subject_counts.values():
        for p, ratio in zip(ROLES, RATIOS):
            assert abs(sc[p] / sum(sc.values()) - ratio) <= .03 + 1e-9
    policy = {
        'scope': 'Only retained frozen outer TRAIN; original outer validation/test unchanged and excluded',
        'target_ratios': dict(zip(ROLES, RATIOS)), 'seed': SEED,
        'unit': 'Complete physical-source DOTS block; joined further if dependent intervals/events require it',
        'stratification': 'Published subject ID and 25 unique nominal stimulus locations; code41 is separate stimulus-off stratum',
        'hard_known_cell_tolerance': 'max(1 window, 10% of subject-position total) from each target count',
        'hard_subject_total_tolerance_percentage_points': 3,
        'minimum_distinct_block_groups_each_known_cell_each_partition': 2,
        'optimization': 'MILP normalized absolute count deviations; weights position1,total5,off0.1,block_rank0.15,recording0.1; SHA256(seed,group,role)*1e-6 tie penalty',
        'solver_time_limit_per_identity_component_seconds': 12,
        'solver_relative_gap_stop': 0.02,
        'solver_limit_note': 'A feasible incumbent is allowed; optimality is not assumed. Stored assignment is authoritative.',
        'measured_gaze_used_for_allocation': False, 'EEG_used_for_allocation': False,
        'outcomes_used_for_allocation': False, 'normalization_fitted': False, 'training_started': False,
        'generalization': 'New blocks of known published subjects; recordings may occur in multiple internal parts',
        'identity_limit': identity['identity_union_semantics'],
        'source_alias_audit_limit': identity['coverage']['does_not_establish_no_other_unrecognized_source_aliases'],
        'stimulus_protocol_url': STIMULUS_PROTOCOL_URL,
        'stimulus_protocol_assumption': STIMULUS_PROTOCOL_ASSUMPTION,
        'unknown_target_policy': 'Retain all97 stimulus-off windows with their block; never impute a nominal target',
        'future_model_condition': 'Measured continuous gaze x,y and subject identity; nominal location is only split metadata',
        'generator_internal_test_policy': 'No model/epoch/sampler selection using internal test; open after freezing choices',
    }
    summary = {
        'status': 'BUILT_PENDING_INDEPENDENT_VALIDATION', 'total_samples': len(prepared),
        'subject_count': len(subject_ids), 'subject_ids': subject_ids,
        'identity_component_count': len(components), 'nominal_position_count': len(expected_positions),
        'known_subject_position_cells': len(subject_ids) * len(expected_positions),
        'sample_counts': dict(counts), 'sample_fractions': {p: counts[p] / len(prepared) for p in ROLES},
        'block_group_counts': dict(Counter(assignments.values())), 'total_block_groups': len(groups),
        'recording_count': len({r['recording_id'] for r in prepared}),
        'subject_sample_counts': subject_counts,
        'stimulus_off_counts': dict(Counter(r['inner_split'] for r in prepared if r['nominal_x'] == '')),
        'nominally_labeled_samples': sum(r['nominal_x'] != '' for r in prepared),
        'all_known_cells_in_all_partitions': True,
        'minimum_known_cell_block_groups': min(min(c['independent_block_group_counts'].values()) for c in coverage if c['stratum'] == 'nominal_position'),
        'original_outer_counts': validation['sample_counts'], 'outer_split_modified': False,
        'EEG_arrays_opened': False, 'model_or_training_executed': False,
        'policy': policy, 'optimization_diagnostics': diagnostics,
    }
    fields = ['sample_index', 'inner_split', 'subject_id', 'component_id', 'recording_id',
              'physical_recording_id', 'block_event_index', 'block_rank', 'presentation_event_index',
              'fixation_event_index', 'start_sample', 'end_sample', 'nominal_x', 'nominal_y', 'group_id']
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator='\n')
    writer.writeheader(); writer.writerows(prepared)
    npz = io.BytesIO()
    np.savez_compressed(npz, **{p: np.array([r['sample_index'] for r in prepared if r['inner_split'] == p], dtype=np.int64) for p in ROLES})
    payloads = {'assignments.csv': buffer.getvalue().encode('utf-8'), 'indices.npz': npz.getvalue(),
                'coverage.json': encoded({'cells': coverage}), 'summary.json': encoded(summary)}
    for relative, digest in binding.items():
        assert sha(ROOT / relative) == digest, 'Frozen input changed during allocation'
    build_manifest = {'schema_version': 1, 'builder_sha256': sha(Path(__file__)),
                      'builder_path': Path(__file__).relative_to(ROOT).as_posix(),
                      'input_sha256': binding,
                      'output_sha256': {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()},
                      'software': {'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__},
                      'policy': policy}
    OUT.mkdir(parents=True, exist_ok=False)
    for name, data in payloads.items():
        (OUT / name).write_bytes(data)
    (OUT / 'build_manifest.json').write_bytes(encoded(build_manifest))
    print(json.dumps({'output': str(OUT), 'counts': dict(counts), 'group_counts': summary['block_group_counts'],
                      'known_cells': summary['known_subject_position_cells'], 'off_counts': summary['stimulus_off_counts']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
