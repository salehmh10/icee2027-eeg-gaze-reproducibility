"""Freeze a component-safe inner split from verified metadata, without EEG/XY reads.

This stage hashes the A0 proof files but never opens the source archive, decodes
an NPZ array, or decodes manifest source-match/target fields. Run it manually
after reviewing the Part B implementation and protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from eeg_gaze.development_data import _manifest_metadata, _REQUIRED_PROOFS
from eeg_gaze.part_b_common import ROOT, CONFIG_PATH, OUTPUT_ROOT, code_hashes, digest, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def subject_key(subject):
    return int(subject.removeprefix('EP'))


def indices_binding(indices):
    payload = json.dumps(indices, separators=(',', ':')).encode('ascii')
    return {'sample_count': len(indices), 'indices_sha256': hashlib.sha256(payload).hexdigest(),
            'indices_encoding': 'UTF-8 JSON integer list with compact separators'}


def prepare():
    config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    data = config['data']
    directory = (ROOT / data['split_dir']).resolve()
    validation_path = directory / 'validation.json'
    require(digest(validation_path) == data['validation_sha256'], 'Frozen A0 validation SHA256 changed')
    validation = json.loads(validation_path.read_text(encoding='utf-8'))
    require(validation.get('status') == 'passed' and validation.get('accepted_for_training') is True
            and validation.get('require_unambiguous_subject_identity') is True,
            'Passed strict-identity A0 validation is required')
    require(validation.get('source_check', {}).get('source_values_verified') is True,
            'A0 source values lack independent verification')
    require(validation.get('archive_sha256') == data['archive_sha256'], 'A0 source binding changed')
    bound = validation['input_artifact_sha256']
    require(_REQUIRED_PROOFS <= bound.keys(), 'A0 validation omits required proof bindings')
    for name, expected in bound.items():
        require(Path(name).name == name, 'Unsafe A0 artifact binding path')
        require(digest(directory / name) == expected, f'A0 proof SHA256 changed: {name}')
    audit_dir = ROOT / 'src' / 'eeg_gaze' / 'data'
    require(digest(audit_dir / 'split_validation.py') == validation['validator_code_sha256'],
            'A0 independent validator code changed')
    builders = validation['builder_code_sha256']
    require(set(builders) == {'clean_split.py', 'deduplicate.py'}, 'Unexpected A0 builder bindings')
    for name, expected in builders.items():
        require(digest(audit_dir / name) == expected, f'A0 builder code changed: {name}')

    manifest_payload = (directory / 'split_manifest.json').read_bytes()
    require(hashlib.sha256(manifest_payload).hexdigest() == bound['split_manifest.json'],
            'A0 manifest changed while reading')
    policy, rows = _manifest_metadata(manifest_payload)
    require(policy.get('protocol_id') == data['a0_protocol_id']
            and policy.get('require_unambiguous_subject_identity') is True,
            'Unsupported A0 identity protocol')
    require(policy.get('exact_split_status') == validation.get('exact_split_status') == 'unverified',
            'Unsupported exact-paper-split claim')
    require(policy.get('archive_sha256') == data['archive_sha256'], 'Manifest source binding changed')
    require(Path(policy['archive_path']).resolve() == Path(data['archive_path']).resolve(),
            'Configured source path differs from the frozen manifest')
    require(policy.get('code_sha256') == builders['clean_split.py']
            and policy.get('deduplication_code_sha256') == builders['deduplicate.py'],
            'Manifest and validator code bindings differ')
    for name, expected in policy['input_artifact_sha256'].items():
        require(bound.get(name) == expected, f'Manifest proof binding differs: {name}')
    require([row['sample_index'] for row in rows] == list(range(len(rows)))
            and len(rows) == validation['archive_schema']['shape'][0],
            'Noncanonical manifest coverage')

    selected = {}
    subject_sets = {}
    components = policy['subject_components']
    for split, expected_subjects in (('train', data['train_subjects']),
                                     ('validation', data['validation_subjects'])):
        selected[split] = [row for row in rows if row['split'] == split]
        subject_sets[split] = {row['subject_id'] for row in selected[split]}
        require(subject_sets[split] == set(expected_subjects), f'Fixed A0 {split} identities changed')
        require({subject for subject, assigned in policy['subject_to_split'].items() if assigned == split}
                == subject_sets[split], f'A0 {split} identity assignment differs')
        require(len(selected[split]) == validation['sample_counts'][split] == data[f'{split}_sample_count'],
                f'Fixed A0 {split} sample count changed')
        require(len(subject_sets[split]) == validation['subject_counts'][split],
                f'A0 {split} published-identity count differs')
        for row in selected[split]:
            subject, component = row['subject_id'], row['component_id']
            require(row['status'] == 'retained' and isinstance(subject, str)
                    and row['candidate_subject_ids'] == [subject]
                    and policy['subject_to_split'].get(subject) == split
                    and policy['component_to_split'].get(component) == split
                    and subject in components.get(component, []),
                    f'A0 {split} row lacks a verified identity/component assignment')
        observed_components = {row['component_id'] for row in selected[split]}
        require(len(observed_components) == validation['component_counts'][split],
                f'A0 {split} component count differs')
    require(not subject_sets['train'] & subject_sets['validation'], 'A0 development identities overlap')

    train_components = {row['component_id'] for row in selected['train']}
    groups = {component: set(components[component]) for component in train_components}
    require(all(group and group <= subject_sets['train'] for group in groups.values()),
            'A training component contains an identity outside original training')
    require(set().union(*groups.values()) == subject_sets['train']
            and sum(map(len, groups.values())) == len(subject_sets['train']),
            'Training source components do not partition the fixed identities')
    split_config = config['inner_split']
    holdout_count = split_config['holdout_subject_count']
    rank = sorted(groups, key=lambda name: (
        hashlib.sha256(f"{split_config['seed']}:{name}".encode('ascii')).hexdigest(), name))
    feasible = (choice for size in range(1, min(holdout_count, len(rank)) + 1)
                for choice in itertools.combinations(range(len(rank)), size)
                if sum(len(groups[rank[index]]) for index in choice) == holdout_count)
    chosen = min(feasible, default=None)
    require(chosen is not None, 'No component-safe split has the requested number of holdout identities')
    inner_validation_components = {rank[index] for index in chosen}
    inner_validation = set().union(*(groups[name] for name in inner_validation_components))
    inner_fit = subject_sets['train'] - inner_validation
    require(len(inner_fit) == config['profiles']['screen']['fit_subject_count']
            and len(inner_validation) == config['profiles']['screen']['validation_subject_count'],
            'Inner published-identity counts differ from the protocol')
    require(all(group <= inner_fit or group <= inner_validation for group in groups.values()),
            'A source component crosses the inner partition')
    inner_fit_rows = [row for row in selected['train'] if row['subject_id'] in inner_fit]
    inner_validation_rows = [row for row in selected['train'] if row['subject_id'] in inner_validation]
    require(inner_fit_rows and inner_validation_rows
            and len(inner_fit_rows) + len(inner_validation_rows) == len(selected['train']),
            'Inner split does not exactly partition original training')

    prepared = {
        'schema_version': 1, 'status': 'prepared', 'protocol_id': config['protocol_id'],
        'archive_path': str(Path(data['archive_path']).resolve()), 'split_dir': str(directory),
        'archive_sha256': data['archive_sha256'], 'archive_hash_recomputed_in_prepare': False,
        'validation_sha256': data['validation_sha256'], 'config_sha256': digest(CONFIG_PATH),
        'code_and_protocol_sha256': code_hashes(),
        'input_artifact_sha256': bound,
        'a0_validator_code_sha256': validation['validator_code_sha256'],
        'a0_builder_code_sha256': builders,
        'train_subjects': sorted(subject_sets['train'], key=subject_key),
        'validation_subjects': sorted(subject_sets['validation'], key=subject_key),
        'inner_fit_subjects': sorted(inner_fit, key=subject_key),
        'inner_validation_subjects': sorted(inner_validation, key=subject_key),
        'inner_fit_components': sorted(train_components - inner_validation_components, key=subject_key),
        'inner_validation_components': sorted(inner_validation_components, key=subject_key),
        'train_component_groups': {name: sorted(groups[name], key=subject_key)
                                   for name in sorted(groups, key=subject_key)},
        'subject_counts': {'train': len(subject_sets['train']), 'validation': len(subject_sets['validation']),
                           'inner_fit': len(inner_fit), 'inner_validation': len(inner_validation)},
        'component_counts': {'train': len(train_components),
                             'validation': validation['component_counts']['validation'],
                             'inner_fit': len(train_components - inner_validation_components),
                             'inner_validation': len(inner_validation_components)},
        'partition_bindings': {
            name: indices_binding([row['sample_index'] for row in split_rows])
            for name, split_rows in {'train': selected['train'], 'validation': selected['validation'],
                                     'inner_fit': inner_fit_rows, 'inner_validation': inner_validation_rows}.items()
        },
        'inner_split': split_config,
        'subject_interpretation': data['subject_interpretation'],
        'exact_paper_split_status': 'unverified',
        'raw_eeg_decoded': False, 'target_arrays_decoded': False,
        'test_evaluated': False, 'test_arrays_accessed': False,
    }
    destination = OUTPUT_ROOT / 'prepared.json'
    if destination.exists():
        require(json.loads(destination.read_text(encoding='utf-8')) == prepared,
                'Existing prepared.json differs; refuse to replace a frozen Part B protocol')
        print(f'Identical preparation already exists: {destination}')
        return
    write_json(destination, prepared)
    print(f'Prepared metadata only: {destination}')
    print(f'Inner fit: {len(inner_fit)} published IDs / {prepared["component_counts"]["inner_fit"]} components; '
          f'inner holdout: {len(inner_validation)} IDs / {len(inner_validation_components)} components.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manual-run', action='store_true', required=True,
                        help='Explicitly create the frozen metadata-only Part B preparation.')
    parser.parse_args()
    prepare()


if __name__ == '__main__':
    main()
