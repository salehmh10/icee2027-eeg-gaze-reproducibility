"""Pure metadata partitioning and nested, label-free B+ support selection.

No function opens an EEG array, prediction file, checkpoint, or filesystem path.
Indices always refer to the original archive, not positions in a filtered array.
Original RAW-file names provide an *inferred* acquisition order; filesystem
mtime and DOTS numbering are deliberately not treated as acquisition times.

The default diversity scheme uses the published five-block DOTS stimulus
protocol, recording/block balance, distinct presentation events and time spread.
Stimulus positions are protocol metadata, never measured eye-tracker labels.
The per-record acquisition software version is unknown, so compatibility with
the published protocol is checked and the remaining assumption is disclosed.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import random
import re


K_VALUES = tuple(range(10, 201, 10))
DEFAULT_REPEATS = 10
DEFAULT_SEED = 20261030
STIMULUS_PROTOCOL_URL = (
    'https://github.com/ardkastrati/EEGEyeNet-DataAcquisition/blob/'
    'b7989bd5b5f0f6ec2e2b7dd51fe12cbf3cd46906/Dots.m')
STIMULUS_PROTOCOL_ASSUMPTION = (
    'Published Dots.m, Dots_2.m and Dots_3.m share this stimulus mapping; '
    'block/code compatibility is checked, but the acquisition software version '
    'of each recording is not independently established. Stimulus coordinates '
    'are not measured gaze coordinates.')
_TARGETS = (
    (400, 300), (650, 500), (400, 100), (100, 450), (700, 450),
    (100, 500), (200, 350), (300, 400), (100, 150), (150, 500),
    (150, 100), (700, 100), (300, 200), (100, 100), (700, 500),
    (500, 400), (600, 250), (650, 100), (400, 300), (200, 250),
    (400, 500), (700, 150), (500, 200), (100, 300), (700, 300),
    (600, 350), (400, 300),
)
_RAW = re.compile(r'\b(EP\d+)\s+(\d{8})\s+(\d{7})\.RAW\b', re.I)


def sampling_policy() -> dict:
    """Serializable, label-free selection policy for a frozen experiment config."""
    return {
        'k_values': list(K_VALUES), 'repeats': DEFAULT_REPEATS, 'seed': DEFAULT_SEED,
        'support_recordings': 2, 'query': 'all later recordings, fixed across K',
        'ordering': 'balanced recording/block round robin; distinct presentation '
                    'events; underrepresented protocol target; spatial then temporal spread',
        'nested': True, 'shared_across_models_and_model_seeds': True,
        'measured_gaze_labels_used_for_sampling': False,
        'stimulus_protocol_url': STIMULUS_PROTOCOL_URL,
        'stimulus_protocol_assumption': STIMULUS_PROTOCOL_ASSUMPTION,
        'unknown_stimulus_code': 41,
        'budget_unit': 'one retained fixation window; not a statistical independence claim',
    }


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'Missing {name}')
    return value


def _source_metadata(row):
    source = row.get('source_match')
    if not isinstance(source, dict):
        raise ValueError('Missing source_match metadata')
    recording = _text(source.get('recording_id'), 'recording_id')
    block = _integer(source.get('block_on_event_index_zero_based'), 'block event')
    event = _integer(source.get('event_index_zero_based'), 'fixation event')
    start = _integer(source.get('start_sample_zero_based'), 'window start')
    end = _integer(source.get('end_sample_exclusive'), 'window end')
    if end <= start:
        raise ValueError('Nonpositive raw sample interval')
    preceding = source.get('preceding_numeric_event')
    if not isinstance(preceding, dict):
        raise ValueError('Missing preceding_numeric_event metadata')
    presentation = _integer(preceding.get('event_index_zero_based'), 'presentation event')
    code = _text(preceding.get('type'), 'presentation event code')
    if not code.isdecimal() or not block <= presentation < event:
        raise ValueError('Inconsistent block/presentation/fixation event metadata')
    return recording, block, event, start, end, presentation, int(code)


def _raw_identity(record):
    comment = _text(record.get('original_file_comments'), 'Original-file metadata')
    matches = _RAW.findall(comment)
    if len(matches) != 1:
        raise ValueError('Original-file metadata must identify exactly one RAW file')
    subject, date, identifier = matches[0]
    if subject.upper() != record.get('subject_id', '').upper():
        raise ValueError('RAW filename and published subject identity disagree')
    # This validates the apparent date/time prefix, not its acquisition meaning.
    try:
        datetime.strptime(date + identifier[:4], '%Y%m%d%H%M')
    except ValueError as error:
        raise ValueError('Invalid date/time prefix in Original-file metadata') from error
    return f'{subject.upper()} {date} {identifier}.RAW', (date, int(identifier))


def _chronological_records(records, override):
    identities = {r['recording_id']: _raw_identity(r) for r in records}
    keys = [value[1] for value in identities.values()]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate original RAW acquisition identifiers')
    inferred_order = sorted(identities, key=lambda rid: identities[rid][1])
    if override is None:
        order = inferred_order
        inferred = True
        evidence = ('Order inferred from original acquisition RAW filename date '
                    'and numeric identifier; not an independently measured '
                    'timestamp. DOTS run numbers and export mtimes are unused.')
        method = 'original_raw_filename_order'
    else:
        if not isinstance(override, dict):
            raise ValueError('Chronology override must contain recording_ids and evidence')
        order = override.get('recording_ids')
        if (not isinstance(order, list) or len(order) != len(identities)
                or len(set(order)) != len(order) or set(order) != set(identities)):
            raise ValueError('Chronology override must list every recording exactly once')
        evidence = _text(override.get('evidence'), 'chronology evidence')
        inferred = override.get('inferred', True)
        if not isinstance(inferred, bool):
            raise ValueError('Chronology inferred flag must be boolean')
        method = 'explicit_reviewed_recording_order'
    return list(order), {
        'method': method, 'chronology_inferred': inferred, 'evidence': evidence,
        'original_raw_files': {rid: identities[rid][0] for rid in order},
        'filename_inferred_order': inferred_order,
    }


def build_partitions(manifest: dict, source_records: dict,
                     chronology: dict | None = None) -> dict:
    """Return ``split -> subject -> fixed support/query partition``.

    Exactly the first two recordings form the support reservoir; all remaining
    recordings form a fixed query. At least 200 retained support windows are
    required. Optional chronology entries are ``{recording_ids, evidence,
    inferred}``, keyed by upper-case published subject ID. Missing/ambiguous
    metadata fails closed instead of choosing a convenient pair of recordings.
    """
    samples = manifest.get('samples')
    records = source_records.get('records')
    if not isinstance(samples, list) or not isinstance(records, list):
        raise ValueError('Expected manifest samples and source records lists')
    if chronology is not None and not isinstance(chronology, dict):
        raise ValueError('Chronology must be a subject-keyed mapping')
    by_record = {}
    for record in records:
        rid = _text(record.get('recording_id'), 'recording_id')
        if rid in by_record:
            raise ValueError('Duplicate source recording_id')
        by_record[rid] = record
    groups = defaultdict(list)
    subject_split, component_split, seen_indices = {}, {}, set()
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
        groups[(split, subject)].append(row)
    if not groups:
        raise ValueError('No retained validation/test rows')
    heldout_subjects = {subject for _, subject in groups}
    if chronology is not None and set(chronology) - heldout_subjects:
        raise ValueError('Chronology contains an unknown held-out subject')
    result = {'validation': {}, 'test': {}}
    for (split, subject), rows in sorted(groups.items()):
        # Include all source recordings, even if one has zero retained windows.
        subject_records = [r for r in records if r.get('subject_id', '').upper() == subject]
        order, evidence = _chronological_records(
            subject_records, (chronology or {}).get(subject))
        if len(order) < 3:
            raise ValueError(f'{subject}: need two support and at least one query recording')
        support_recordings, query_recordings = order[:2], order[2:]
        identities = {}
        for rid in order:
            raw = _raw_identity(by_record[rid])[0]
            sha = _text(by_record[rid].get('sha256'), 'source SHA256')
            for token in (('raw', raw), ('sha256', sha)):
                if token in identities:
                    raise ValueError('Aliased physical recording would leak raw intervals/events')
                identities[token] = rid
        support, query, seen_events = [], [], set()
        counts = Counter()
        for row in rows:
            rid, block, event, start, end, presentation, _ = _source_metadata(row)
            physical = _raw_identity(by_record[rid])[0]
            key = (physical, event)
            if key in seen_events:
                raise ValueError('Duplicate fixation-event window in retained rows')
            seen_events.add(key)
            # Disjoint physical recordings mean raw intervals and presentation
            # event groups cannot cross support/query, even if offsets coincide.
            target = support if rid in support_recordings else query
            target.append(row['sample_index'])
            counts[rid] += 1
        if len(support) < max(K_VALUES):
            raise ValueError(f'{subject}: only {len(support)} support windows; need 200')
        if not query:
            raise ValueError(f'{subject}: empty fixed query')
        result[split][subject] = {
            'support_indices': sorted(support), 'query_indices': sorted(query),
            'support_recordings': support_recordings, 'query_recordings': query_recordings,
            'recording_order': order, 'recording_counts': {rid: counts[rid] for rid in order},
            'support_count': len(support), 'query_count': len(query),
            'chronology_evidence': evidence,
            'chronology_inferred': evidence['chronology_inferred'],
            'leakage_checks': {'archive_indices_disjoint': True,
                               'physical_recordings_disjoint': True,
                               'fixation_events_disjoint': True,
                               'raw_sample_intervals_disjoint': True},
            'stimulus_protocol_assumption': STIMULUS_PROTOCOL_ASSUMPTION,
        }
    return result


def _stimulus_position(code, block_rank):
    if code == 41:
        return None  # Stimulus-off is not a target position.
    normal = block_rank in {1, 2, 5}
    if (normal and not 101 <= code <= 127) or (not normal and not 1 <= code <= 27):
        raise ValueError('Event code/block incompatible with published DOTS protocol')
    return _TARGETS[code - 101 if normal else code - 1]


def diverse_order(rows: list[dict], support_indices: list[int], repeat: int,
                  seed: int = DEFAULT_SEED, *, use_stimulus_protocol: bool = True) -> list[int]:
    """Return one shared nested order; each budget takes its prefix ``order[:K]``.

    At every complete round each nonempty recording/block contributes one
    window. Within a stratum, prefer a not-yet-used presentation event, then an
    underrepresented protocol target, spatial separation and temporal spread.
    Exhausted strata are skipped. Repeats change tie-breaks and initial anchors.
    No code path accesses ``source_xy`` or any outcome/prediction/EEG value.
    Only requested support rows enter the ordering; query metadata is unused.
    """
    _integer(repeat, 'repeat')
    _integer(seed, 'seed')
    if len(support_indices) != len(set(support_indices)) or not support_indices:
        raise ValueError('Support indices must be nonempty and unique')
    wanted = set(support_indices)
    selected = {}
    for row in rows:
        index = row.get('sample_index')
        if index in wanted:
            if index in selected:
                raise ValueError('Duplicate selected support sample_index')
            selected[index] = row
    if set(selected) != wanted:
        raise ValueError('Support index absent from metadata')
    subjects = {_text(r.get('subject_id'), 'subject_id').upper() for r in selected.values()}
    splits = {r.get('split') for r in selected.values()}
    if len(subjects) != 1 or len(splits) != 1 or not splits <= {'validation', 'test'}:
        raise ValueError('Support must belong to one held-out subject and split')
    if any(row.get('status') != 'retained' for row in selected.values()):
        raise ValueError('Support contains a nonretained row')
    metadata = {index: _source_metadata(row) for index, row in selected.items()}
    recording_blocks = defaultdict(set)
    for rid, block, *_ in metadata.values():
        recording_blocks[rid].add(block)
    if len(recording_blocks) != 2:
        raise ValueError('Support must contain exactly two recordings')
    if use_stimulus_protocol and any(len(v) != 5 for v in recording_blocks.values()):
        raise ValueError('Published DOTS mapping requires five blocks per support recording')
    rank = {(rid, block): i + 1 for rid, blocks in recording_blocks.items()
            for i, block in enumerate(sorted(blocks))}
    strata, positions = defaultdict(list), {}
    for index in sorted(metadata):
        rid, block, _, _, _, _, code = metadata[index]
        strata[(rid, block)].append(index)
        positions[index] = _stimulus_position(code, rank[(rid, block)]) if use_stimulus_protocol else None
    payload = f'{seed}|{repeat}|{next(iter(subjects))}'.encode('utf-8')
    rng = random.Random(int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big'))
    ties = {index: rng.random() for index in sorted(metadata)}
    keys = sorted(strata)
    rng.shuffle(keys)
    event_counts, target_counts = Counter(), Counter()
    chosen_positions, chosen_times = [], defaultdict(list)
    order = []
    while len(order) < len(selected):
        for key in keys:
            pool = strata[key]
            if not pool:
                continue
            def priority(index):
                rid, _, _, start, _, presentation, _ = metadata[index]
                position = positions[index]
                distance = (min((position[0] - p[0]) ** 2 + (position[1] - p[1]) ** 2
                                for p in chosen_positions)
                            if position is not None and chosen_positions else 0)
                time_distance = (min(abs(start - t) for t in chosen_times[key])
                                 if chosen_times[key] else 0)
                return (-event_counts[(rid, presentation)], position is not None,
                        -target_counts[position], distance, time_distance, ties[index])
            index = max(pool, key=priority)
            pool.remove(index)
            order.append(index)
            rid, _, _, start, _, presentation, _ = metadata[index]
            event_counts[(rid, presentation)] += 1
            chosen_times[key].append(start)
            position = positions[index]
            if position is not None:
                target_counts[position] += 1
                chosen_positions.append(position)
    return order
