"""Check saved bank-audit evidence using only packaged metadata.

This command does not open external condition/EEG arrays, import NumPy, load
models, or repeat the original local-array audit. It checks that the recorded
observations agree with the frozen production identity and source hashes.
"""
from pathlib import Path
import argparse
import hashlib
import json


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root.resolve()
    def path(relative):
        result = (root / relative).resolve()
        require(result.is_relative_to(root), 'Evidence path escapes repository')
        return result
    def read(relative):
        return json.loads(path(relative).read_text(encoding='utf-8'))
    def sha(p):
        with p.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    audit = read('provenance/bank_conditions_audit.json')
    require(audit['schema_version'] == 1, 'Unsupported audit schema')
    require(audit['status'] == 'pass_with_explicit_replay_limitations', 'Audit did not pass')
    require(not audit['failed_checks'] and not audit['hash_mismatches'], 'Audit contains failures')
    require(len(audit['checks']) == 56 and all(v is True for v in audit['checks'].values()), 'Expected 56 passing recorded checks')
    obs = audit['observed_conditions']
    require((obs['rows'], obs['unique_source_indices'], obs['repeated_conditions']) == (13793, 9656, 4137), 'Incorrect conditioning counts')
    require(obs['condition_occurrence_counts'] == {'0': 9656, '1': 4137}, 'Incorrect repetition allocation')
    require(obs['source_multiplicity'] == {'1': 5519, '2': 4137}, 'Incorrect source multiplicity')
    require(obs['unique_condition_overlap_with_inner_partitions'] == {'train': 9656, 'validation': 0, 'test': 0}, 'Condition/inner split mismatch')
    require(obs['unique_condition_overlap_with_outer_partitions'] == {'train': 9656, 'validation': 0, 'test': 0, 'excluded': 0}, 'Condition/outer split mismatch')
    require(obs['normalization_max_abs_error'] == 0.0, 'Condition normalization mismatch')
    require(obs['rows_or_coordinates_exported'] is False, 'Row-level data export is not in scope')
    base = 'artifacts/c_generator_g8_production_v1/g8_memory_epoch_032_euler_100/best_flow/'
    summary = read(base + 'summary.json')
    bank = audit['observed_production_bank']
    saved = audit['saved_checkpoint_and_panel_evidence']
    require(summary['status'] == 'completed' and summary['test_accessed'] is False, 'Production status mismatch')
    require(summary['candidate'] == audit['candidate'] == 'g8_memory_epoch_032_euler_100', 'Candidate mismatch')
    require(bank['sha256'] == summary['artifact_sha256']['bank/eeg.npy'] == summary['bank']['eeg_sha256'], 'EEG bank identity mismatch')
    require(obs['condition_file_sha256'] == summary['artifact_sha256']['conditions.npz'] == summary['bank']['identity']['conditions_sha256'], 'Condition identity mismatch')
    require(bank['shape'] == summary['bank']['shape'] == [13793, 128, 500], 'Bank dimensions mismatch')
    require(bank['dtype'] == summary['bank']['dtype'] == 'float32', 'Bank dtype mismatch')
    require(bank['size_bytes'] == 13793 * 128 * 500 * 4 + bank['data_offset_bytes'], 'Bank byte length mismatch')
    require(saved['g8_selected_checkpoint_sha256'] == summary['bank']['identity']['checkpoint_sha256'], 'Checkpoint identity mismatch')
    require((saved['g6_base_epoch'], saved['g8_selected_epoch'], saved['sampling_steps'], saved['panel_count']) == (30, 32, 100, 500), 'Epoch/sampler/panel mismatch')
    require(len(saved['production_panel_equal_fields']) == 12 and all(saved['production_panel_equal_fields'].values()), 'Production/panel contract mismatch')
    require(not path(base + 'bank/eeg.npy').exists() and not path(base + 'conditions.npz').exists(), 'External arrays must not be packaged')
    file_count = pointer_count = external_reference_count = 0
    for evidence in audit['evidence_files']:
        if evidence['packaged']:
            p = path(evidence['path'])
            require(p.is_file(), 'Missing packaged evidence: ' + evidence['path'])
            digest = sha(p)
            require(digest == evidence['package_sha256'] == evidence['observed_sha256'], 'Evidence hash mismatch: ' + evidence['path'])
            file_count += 1
        for ref in evidence.get('recorded_hash_references', []):
            if not path(ref['document']).is_file():
                external_reference_count += 1
                continue
            value = read(ref['document'])
            for token in ref['json_pointer'].split('/')[1:]:
                token = token.replace('~1', '/').replace('~0', '~')
                value = value[int(token)] if isinstance(value, list) else value[token]
            require(value == ref['sha256'], 'Recorded hash pointer mismatch: ' + ref['document'])
            pointer_count += 1
    require(file_count == 82, 'Expected 82 packaged bank-evidence files')
    require(pointer_count == 135 and external_reference_count == 0, 'Evidence reference coverage changed')
    print(json.dumps({'status': 'passed', 'scope': 'saved audit and packaged metadata only',
        'recorded_local_checks': len(audit['checks']), 'packaged_source_hashes_checked': file_count,
        'packaged_hash_references_checked': pointer_count, 'references_to_external_documents': external_reference_count,
        'external_arrays_opened': 0, 'model_inferences': 0, 'new_test_evaluations': 0}, indent=2))


if __name__ == '__main__':
    main()
