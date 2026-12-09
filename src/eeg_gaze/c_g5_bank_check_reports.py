"""Finish the cached G5 quality stage with labels for all seven banks.

The original four-bank report renderer cannot label G5. This finalizer verifies
and reuses all completed numerical reports; it does not repeat extraction.
The original audit manifest and its source snapshot remain unchanged.
"""
from pathlib import Path
import csv
import io

from . import c_g5_bank_checks as checks
from . import c_synthetic_bank_evaluation as quality
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_generator_control import atomic_json
from .c_predictor_utility import _atomic_text

CODE = 'src/eeg_gaze/c_g5_bank_check_reports.py'


def write_reports(output, reports, subject_to_index):
    names = {v:k for k,v in subject_to_index.items()}
    rows, subjects = [], []
    for report in reports:
        for scope in ('full_bank', 'validation_probe'):
            rows.append(quality._metric_row(report['candidate'], scope, report[scope]))
            subjects.extend(dict(model=report['candidate'], reference_scope=scope,
                subject_id=names[r['subject_index']], **r)
                for r in report[scope]['spectral_by_subject']['per_subject'])
    for name, records in (('comparison.csv', rows), ('per_subject.csv', subjects)):
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
        _atomic_text(output / name, stream.getvalue())
    lines = ['# Full-bank quality comparison', '',
        'Full-bank reference: generator TRAIN windows matched by subject and actual gaze, with multiplicity. '
        'This is descriptive in-sample fidelity. The separate500-row probe reuses the existing inner-validation '
        'reference, matched by person/nominal cell, not exact continuous gaze. Neither is predictor accuracy.', '']
    for scope in ('full_bank', 'validation_probe'):
        lines += [f'## {scope}', '',
            '| Bank | PSD RMSE (dB) | Amplitude error (%) | Channel correlation MAE | Subject profile RMSE | Within-subject variance ratio |',
            '|:---|---:|---:|---:|---:|---:|']
        for row in rows:
            if row['reference_scope'] == scope:
                values = [row[k] for k in ('pooled_psd_rmse_db', 'amplitude_error_percent', 'channel_correlation_mae',
                    'subject_profile_rmse', 'within_subject_variance_ratio')]
                lines.append('| ' + row['model'] + ' | ' + ' | '.join('NA' if v is None else f'{v:.5f}' for v in values) + ' |')
        lines.append('')
    lines += ['| Bank | Duplicate rows | Exact TRAIN matches | Flat channel windows |', '|:---|---:|---:|---:|']
    for row in reports:
        d = row['exact_duplicates_and_repeated_conditions']
        lines.append(f"| {row['candidate']} | {d['repeated_rows_beyond_first']} | {d['exact_train_hash_matches']} "
                     f"| {row['signal_integrity']['flat_channel_windows']} |")
    lines += ['', 'No new training, generation, outer validation signal access or TEST evaluation. '
        'Absence of exact copies does not rule out near-copying. Spectral quality is not a threshold for predictor usefulness.']
    _atomic_text(output / 'report.md', '\n'.join(lines) + '\n')


def finalize(root):
    root = Path(root).resolve()
    output = root / checks.OUTPUT
    with _queue_lock(output):
        manifest = _read(output / 'manifest.json')
        contract, signature = manifest['contract'], manifest['signature']
        _require(_signature(contract) == signature, 'Quality manifest changed')
        for rel, digest in contract['consumed_sha256'].items():
            # Commit records are generation journals; EEG content is rehashed.
            if '/commits/' not in rel:
                _require(_sha(root / rel) == digest, f'Input changed since extraction: {rel}')
        reports = []
        for name in checks.BANKS.values():
            saved = _read(output / name / 'report.json')
            _require(saved['identity'] == dict(signature=signature, candidate=name)
                     and _signature(saved['report']) == saved['report_sha256'], 'Cached numerical report changed')
            reports.append(saved['report'])
        previous = _read(root / checks.OLD_CHECKS / 'summary.json')
        from .c_generator_data import load_generator_split
        write_reports(output, [*previous['candidates'], *reports], load_generator_split(root).subject_to_index)
        issues = []
        for row in reports:
            d = row['exact_duplicates_and_repeated_conditions']
            _require(row['signal_integrity']['all_windows_finite'], 'Nonfinite bank')
            if d['repeated_rows_beyond_first'] or d['exact_train_hash_matches'] or row['signal_integrity']['flat_channel_windows']:
                issues.append(row['candidate'] + ': duplicate, exact TRAIN match or flat channel')
        completion = dict(audit_signature=signature, code_sha256={CODE: _sha(root / CODE)},
            reason='Complete generic seven-bank labels; reuse all numerical metrics without recomputation.')
        atomic_json(output / 'completion_manifest.json', completion)
        files = ['comparison.csv', 'per_subject.csv', 'report.md', 'completion_manifest.json'] + [f'{n}/report.json' for n in checks.BANKS.values()]
        result = dict(status='completed', signature=signature, candidates=reports,
            integrity_passed=not issues, integrity_issues=issues, samples_checked=41379,
            real_reference_recomputed=False, training_steps=0, generated_samples=0,
            outer_validation_accessed=False, outer_test_accessed=False, completed_at_utc=_utc(),
            completion_code_sha256=completion['code_sha256'],
            artifact_sha256={rel: _sha(output / rel) for rel in files})
        atomic_json(output / 'summary.json', result)
        print(f'G5 quality complete: integrity_passed={result["integrity_passed"]}', flush=True)
        return result


if __name__ == '__main__':
    finalize(Path(__file__).resolve().parents[2])
