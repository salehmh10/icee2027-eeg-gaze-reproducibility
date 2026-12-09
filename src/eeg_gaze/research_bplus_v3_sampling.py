"""Pure metadata selection for the all-recordings B+ v3 protocol.

Two hundred support windows are shared by every model for a person/repeat.
The complementary query is purged of whole connected components of shared
presentations or overlapping RAW intervals. No function reads files, EEG,
predictions, measured gaze labels, or model weights.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import random

from .research_bplus_sampling import (
    STIMULUS_PROTOCOL_ASSUMPTION, STIMULUS_PROTOCOL_URL,
    _chronological_records, _integer, _raw_identity, _source_metadata,
    _stimulus_position, _text,
)


DEFAULT_REPEATS = 10
DEFAULT_SEED = 20261101
BUDGET = 200


def sampling_policy() -> dict:
    return {
        'k_values': [BUDGET], 'repeats': DEFAULT_REPEATS, 'seed': DEFAULT_SEED,
        'budget_unit': 'one retained fixation window; 200 total per person',
        'recordings': 'all six available recordings; EP88 has five and uses all five',
        'recording_balance': '33/34 per recording for six; 40 each for EP88',
        'diversity': 'distinct leakage components; recording/block balance; '
                     'underrepresented protocol targets; spatial and temporal spread',
        'query': 'remaining windows after whole-component purge, separately for each repeat',
        'purge': 'transitive closure of shared presentation events and overlapping '
                 'half-open RAW sample intervals within a physical recording',
        'shared_across_models_and_model_seeds': True,
        'measured_gaze_labels_used_for_sampling': False,
        'stimulus_protocol_url': STIMULUS_PROTOCOL_URL,
        'stimulus_protocol_assumption': STIMULUS_PROTOCOL_ASSUMPTION,
        'generalization': 'held-out windows in recordings partly represented in support; '
                          'not transfer to entirely unseen recordings',
    }


def _configuration(repeats, seed, budget):
    _integer(repeats, 'repeats')
    _integer(seed, 'seed')
    _integer(budget, 'budget')
    if repeats < 1 or budget != BUDGET:
        raise ValueError('v3 requires positive repeats and only budget 200')


def _rng(seed, subject, repeat):
    payload = f'bplus-v3|{seed}|{subject}|{repeat}'.encode('utf-8')
    return random.Random(int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big'))


def _leakage_components(metadata):
    """Join both overlap and presentation edges before choosing any window."""
    parent = {index: index for index in metadata}

    def find(index):
        while index != parent[index]:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[max(left, right)] = min(left, right)

    records = defaultdict(list)
    presentations = {}
    for index in sorted(metadata):
        rid, _, _, start, end, presentation, _ = metadata[index]
        records[rid].append((start, end, index))
        key = (rid, presentation)
        if key in presentations:
            join(index, presentations[key])
        else:
            presentations[key] = index
    for intervals in records.values():
        anchor, right = None, None
        for start, end, index in sorted(intervals):
            if right is not None and start < right:
                join(index, anchor)
                right = max(right, end)
            else:
                anchor, right = index, end
    return {index: f'{metadata[index][0]}::component::{find(index)}'
            for index in sorted(metadata)}


def _draw(metadata, groups, positions, order, *, subject, repeat, seed, budget):
    rng = _rng(seed, subject, repeat)
    base_order = list(order)
    _rng(seed, subject, 'quota-order').shuffle(base_order)
    base, extra = divmod(budget, len(order))
    # Rotate the surplus quota rather than always favouring the first recordings.
    bonus = {base_order[(repeat * extra + i) % len(order)] for i in range(extra)}
    quotas = {rid: base + (rid in bonus) for rid in order}
    ties = {index: rng.random() for index in sorted(metadata)}
    pools = {rid: [i for i in sorted(metadata) if metadata[i][0] == rid]
             for rid in order}
    for rid in order:
        components = Counter(groups[i] for i in pools[rid])
        if len(components) < 2:
            raise ValueError(f'{subject}/{rid}: need a separate query leakage component')
        if len(components) <= quotas[rid]:
            # If unique components cannot fill K, permit support siblings but
            # leave one entire component untouched. Reserving the smallest
            # maximizes the feasible support pool without looking at labels.
            reserve = min(components, key=lambda g: (components[g],
                          min(ties[i] for i in pools[rid] if groups[i] == g), g))
            pools[rid] = [i for i in pools[rid] if groups[i] != reserve]
        if len(pools[rid]) < quotas[rid]:
            raise ValueError(f'{subject}/{rid}: insufficient windows for balanced '
                             'support and a disjoint query')
    counts, component_counts, block_counts, target_counts = (
        Counter(), Counter(), Counter(), Counter())
    chosen_positions, chosen_times, support = [], defaultdict(list), []
    traversal = list(order)
    rng.shuffle(traversal)
    while len(support) < budget:
        for rid in traversal:
            if counts[rid] >= quotas[rid]:
                continue

            def priority(index):
                _, block, _, start, _, _, _ = metadata[index]
                key, position = (rid, block), positions[index]
                distance = (min((position[0] - p[0]) ** 2 + (position[1] - p[1]) ** 2
                                for p in chosen_positions)
                            if position is not None and chosen_positions else 0)
                time_distance = (min(abs(start - t) for t in chosen_times[key])
                                 if chosen_times[key] else 0)
                return (-component_counts[groups[index]], -block_counts[key],
                        position is not None, -target_counts[position],
                        distance, time_distance, ties[index])

            index = max(pools[rid], key=priority)
            pools[rid].remove(index)
            support.append(index)
            _, block, _, start, _, _, _ = metadata[index]
            counts[rid] += 1
            component_counts[groups[index]] += 1
            block_counts[(rid, block)] += 1
            chosen_times[(rid, block)].append(start)
            if positions[index] is not None:
                chosen_positions.append(positions[index])
                target_counts[positions[index]] += 1
    support_set, touched = set(support), {groups[i] for i in support}
    excluded = [i for i in sorted(metadata) if i not in support_set and groups[i] in touched]
    query = [i for i in sorted(metadata) if groups[i] not in touched]

    def by_record(indices):
        c = Counter(metadata[i][0] for i in indices)
        return {rid: c[rid] for rid in order}

    return {
        'repeat': repeat, 'support_indices': support, 'query_indices': query,
        'excluded_indices': excluded, 'support_count': len(support),
        'query_count': len(query), 'excluded_count': len(excluded),
        'support_recording_counts': by_record(support),
        'query_recording_counts': by_record(query),
        'excluded_recording_counts': by_record(excluded),
        'support_groups': [groups[i] for i in support],
        'unique_support_groups': len(touched),
    }


def build_partitions(manifest: dict, source_records: dict, *,
                     repeats: int = DEFAULT_REPEATS, seed: int = DEFAULT_SEED,
                     budget: int = BUDGET) -> dict:
    """Return split/person partitions without accessing outcomes or files.

    Subject membership is taken from the existing manifest and never reassigned.
    The caller must additionally compare its subject roster and full index
    universe with the frozen preceding experiment. EP88 is the sole allowed
    five-recording exception; every other included person must have six.
    """
    _configuration(repeats, seed, budget)
    samples, records = manifest.get('samples'), source_records.get('records')
    if not isinstance(samples, list) or not isinstance(records, list):
        raise ValueError('Expected manifest samples and source records lists')
    by_record = {}
    for record in records:
        rid = _text(record.get('recording_id'), 'recording_id')
        if rid in by_record:
            raise ValueError('Duplicate source recording_id')
        by_record[rid] = record
    subject_split, component_split, seen_indices = {}, {}, set()
    person_rows = defaultdict(list)
    for row in samples:
        if row.get('status') != 'retained':
            continue
        split = row.get('split')
        if split not in {'train', 'validation', 'test'}:
            raise ValueError('Retained row has invalid split')
        subject = _text(row.get('subject_id'), 'subject_id').upper()
        component = _text(row.get('component_id'), 'component_id')
        for key, known in ((subject, subject_split), (component, component_split)):
            if key in known and known[key] != split:
                raise ValueError('Subject/component crosses train/validation/test split')
            known[key] = split
        index = _integer(row.get('sample_index'), 'sample_index')
        if index in seen_indices:
            raise ValueError('Duplicate retained sample_index')
        seen_indices.add(index)
        if split == 'train':
            continue
        if row.get('source_match_count', 1) != 1:
            raise ValueError('Ambiguous recording/event provenance in held-out row')
        rid, *_ = _source_metadata(row)
        if rid not in by_record:
            raise ValueError(f'Missing source record for {rid}')
        if by_record[rid].get('subject_id', '').upper() != subject:
            raise ValueError('Row/source published subject identity disagreement')
        if row['source_match'].get('subject_id', subject).upper() != subject:
            raise ValueError('Row/source_match subject identity disagreement')
        person_rows[(split, subject)].append(row)
    if not person_rows:
        raise ValueError('No retained validation/test rows')
    result = {'validation': {}, 'test': {}}
    physical_identities = {}
    for (split, subject), rows in sorted(person_rows.items()):
        person_records = [r for r in records if r.get('subject_id', '').upper() == subject]
        order, chronology = _chronological_records(person_records, None)
        expected = 5 if subject == 'EP88' else 6
        if len(order) != expected:
            raise ValueError(f'{subject}: expected {expected} recordings, found {len(order)}')
        for rid in order:
            raw = _raw_identity(by_record[rid])[0]
            sha = _text(by_record[rid].get('sha256'), 'source SHA256')
            for token in (('raw', raw), ('sha256', sha)):
                if token in physical_identities:
                    raise ValueError('Aliased physical recording would leak intervals/events')
                physical_identities[token] = rid
        metadata = {r['sample_index']: _source_metadata(r) for r in rows}
        event_keys = [(m[0], m[2]) for m in metadata.values()]
        if len(event_keys) != len(set(event_keys)):
            raise ValueError('Duplicate fixation-event window in retained rows')
        blocks = defaultdict(set)
        for rid, block, *_ in metadata.values():
            blocks[rid].add(block)
        if set(blocks) != set(order) or any(len(blocks[rid]) != 5 for rid in order):
            raise ValueError('Every recording must have retained windows from five DOTS blocks')
        rank = {(rid, block): n + 1 for rid in order
                for n, block in enumerate(sorted(blocks[rid]))}
        positions = {i: _stimulus_position(m[6], rank[(m[0], m[1])])
                     for i, m in metadata.items()}
        groups = _leakage_components(metadata)
        counts = Counter(m[0] for m in metadata.values())
        result[split][subject] = {
            'all_indices': sorted(metadata), 'total_count': len(metadata),
            'recording_order': order,
            'recording_counts': {rid: counts[rid] for rid in order},
            'sample_recordings': {str(i): metadata[i][0] for i in sorted(metadata)},
            'sample_groups': {str(i): groups[i] for i in sorted(metadata)},
            'chronology_evidence': chronology,
            'available_recording_exception': subject == 'EP88',
            'draws': [_draw(metadata, groups, positions, order, subject=subject,
                            repeat=repeat, seed=seed, budget=budget)
                      for repeat in range(repeats)],
            'sampling_seed': seed,
            'stimulus_protocol_assumption': STIMULUS_PROTOCOL_ASSUMPTION,
            'leakage_checks': {
                'archive_indices_disjoint': True, 'fixation_events_disjoint': True,
                'presentation_components_disjoint': True,
                'raw_sample_intervals_disjoint': True,
                'same_physical_recordings_intentionally_shared': True,
            },
        }
    validate_partitions(result, repeats=repeats, budget=budget)
    return result


def validate_partitions(partitions: dict, *, repeats: int = DEFAULT_REPEATS,
                        budget: int = BUDGET) -> None:
    """Validate frozen metadata structure, quotas, and whole-component purge.

    This cannot establish provenance from scratch: callers bind the manifest,
    source metadata, implementation, and these partitions by their hashes.
    """
    _configuration(repeats, DEFAULT_SEED, budget)
    if not isinstance(partitions, dict) or set(partitions) != {'validation', 'test'}:
        raise ValueError('Partitions must contain validation and test')
    subjects, archive_indices = set(), set()
    for split, people in partitions.items():
        if not isinstance(people, dict):
            raise ValueError('Invalid subject partition mapping')
        for subject, part in people.items():
            if subject in subjects:
                raise ValueError('Subject crosses validation/test partitions')
            subjects.add(subject)
            universe = part['all_indices']
            if (not isinstance(universe, list) or any(type(i) is not int or i < 0 for i in universe)
                    or len(universe) != len(set(universe)) or not universe
                    or part['total_count'] != len(universe)):
                raise ValueError('Invalid all_indices universe/count')
            if archive_indices.intersection(universe):
                raise ValueError('Archive index crosses person partitions')
            archive_indices.update(universe)
            universe = set(universe)
            recordings, groups = part['sample_recordings'], part['sample_groups']
            if set(recordings) != {str(i) for i in universe} or set(groups) != set(recordings):
                raise ValueError('Sample recording/group map does not cover universe')
            if any(not isinstance(g, str) or not g for g in groups.values()):
                raise ValueError('Missing sample leakage group')
            order = part['recording_order']
            expected = 5 if subject == 'EP88' else 6
            if (len(order) != expected or len(set(order)) != expected
                    or set(recordings.values()) != set(order)):
                raise ValueError('Invalid available recording roster')
            group_recordings = defaultdict(set)
            for index, group in groups.items():
                group_recordings[group].add(recordings[index])
            if any(len(v) != 1 for v in group_recordings.values()):
                raise ValueError('Leakage component spans physical recordings')
            observed_counts = dict(Counter(recordings.values()))
            if observed_counts != part['recording_counts']:
                raise ValueError('Recording counts disagree with universe')
            draws = part['draws']
            if len(draws) != repeats:
                raise ValueError('Unexpected number of support repeats')
            for repeat, draw in enumerate(draws):
                if draw['repeat'] != repeat:
                    raise ValueError('Support repeat indices must be consecutive')
                collections = [draw[f'{name}_indices'] for name in ('support', 'query', 'excluded')]
                if any(not isinstance(v, list) or any(type(i) is not int for i in v)
                       or len(v) != len(set(v)) for v in collections):
                    raise ValueError('Draw indices must be unique lists')
                support, query, excluded = map(set, collections)
                if support & query or support & excluded or query & excluded:
                    raise ValueError('Support/query/excluded overlap')
                if support | query | excluded != universe:
                    raise ValueError('Support/query/excluded do not cover universe')
                if len(support) != budget or not query:
                    raise ValueError('Draw must contain exactly 200 support and nonempty query')
                support_groups = {groups[str(i)] for i in support}
                expected_excluded = {i for i in universe - support if groups[str(i)] in support_groups}
                if excluded != expected_excluded:
                    raise ValueError('Query leakage or incomplete whole-component purge')
                if draw['support_groups'] != [groups[str(i)] for i in draw['support_indices']]:
                    raise ValueError('Support groups are not aligned with support indices')
                if draw['unique_support_groups'] != len(support_groups):
                    raise ValueError('Wrong unique support component count')
                for name, indices in zip(('support', 'query', 'excluded'), (support, query, excluded)):
                    if draw[f'{name}_count'] != len(indices):
                        raise ValueError('Draw count disagrees with indices')
                    counts = Counter(recordings[str(i)] for i in indices)
                    expected_counts = {rid: counts[rid] for rid in order}
                    if draw[f'{name}_recording_counts'] != expected_counts:
                        raise ValueError('Draw recording counts disagree with indices')
                    if name in {'support', 'query'} and any(counts[rid] < 1 for rid in order):
                        raise ValueError('Every recording must appear in support and query')
                    if name == 'support' and (min(counts.values()) < 2
                                             or max(counts.values()) - min(counts.values()) > 1):
                        raise ValueError('Support recording quotas are not balanced')
