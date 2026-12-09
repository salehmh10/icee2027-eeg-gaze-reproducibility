#!/usr/bin/env python3
"""Export/check reader-facing Table I files using audited saved metadata only.

Default checks results/main_results.csv and results/README.md without writing.
--write regenerates those two packaging files. No model or EEG access occurs.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from verify_numbers import audit, MODELS, PANELS, PAPER, need

CONDITIONS = {
    'real_only_r100': 'Full real',
    'synthetic_g8_memory_epoch032': 'Synthetic only',
    'g8_memory_epoch032_head5_to_real': 'Synthetic -> real',
    'real_head5_to_real': 'Real -> real',
    'real_only_r10': '10% real',
    'mixed_r10_g8_memory_epoch032': '10% real + synthetic',
    'real_only_r20': '20% real',
    'mixed_r20_g8_memory_epoch032': '20% real + synthetic',
}


def render(root: Path):
    evidence, _ = audit(root)
    summary_path = 'artifacts/c_icee_frozen_test_v1/summary.json'
    summary = json.loads((root / summary_path).read_text(encoding='utf-8'))
    summary_hash = next(x['sha256'] for x in evidence['authority'] if x['path'] == summary_path)
    rows = []
    for index, cell in enumerate(evidence['table_I_cells']):
        pointer = cell['summary']['json_pointer']
        group, row_number = pointer.strip('/').split('/')
        saved = summary[group][int(row_number)]
        mean = saved['coordinate_rmse_mm_mean']
        sd = saved['coordinate_rmse_mm_sd']
        need(group == 'main' and saved['n_seeds'] == 3, 'Table I must contain only main three-seed groups')
        rows.append({
            'table': 'I', 'panel': cell['panel'], 'regressor': cell['row'],
            'predictor': cell['predictor'], 'arm': cell['arm'], 'condition': CONDITIONS[cell['arm']],
            'n_seeds': saved['n_seeds'], 'seeds': ';'.join(str(x) for x in saved['seeds']),
            'n_test_windows': 2779,
            'coordinate_rmse_mm_mean': mean, 'coordinate_rmse_mm_sample_sd': sd,
            'mean_display_2dp': f'{mean:.2f}', 'sample_sd_display_2dp': f'{sd:.2f}',
            'seed_11_coordinate_rmse_mm': saved['per_seed']['11'],
            'seed_22_coordinate_rmse_mm': saved['per_seed']['22'],
            'seed_33_coordinate_rmse_mm': saved['per_seed']['33'],
            'summary_path': summary_path, 'summary_json_pointer': pointer,
            'summary_sha256': summary_hash,
            'evidence_path': 'provenance/table_evidence.json',
            'evidence_json_pointer': f'/table_I_cells/{index}'})
    need(len(rows) == 32, 'Require exactly 32 Table I cells')
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    lookup = {(row['predictor'], row['arm']): row for row in rows}
    text = [
        '# Saved main results', '',
        f'These are the Table I results from the verified manuscript in [`{PAPER}`](../{PAPER}/main.tex). '
        'The CSV contains 32 model-condition rows, with the full-precision means and sample standard deviations '
        'stored in the authoritative frozen summary. Lower test coordinate RMSE is better.', '',
        '[Download/view main_results.csv](main_results.csv). Each row also includes all three per-seed values, '
        'a pointer and original SHA256 for the summary, and a pointer to the cell-level record evidence.', '',
        'All values below are coordinate RMSE in millimeters, mean ± sample SD over predictor seeds 11, 22 and 33. '
        'The sample SD uses `ddof=1`. Every run scores the same 2,779 real test windows without calibration.', '',
    ]
    for panel, arms in PANELS.items():
        title = 'Full-budget training and continuation' if panel == 'A' else 'Limited real data and synthetic supplementation'
        text += [f'## Panel {panel}: {title}', '',
                 '| Regressor | ' + ' | '.join(CONDITIONS[arm] for arm in arms) + ' |',
                 '| --- | ' + ' | '.join('---:' for _ in arms) + ' |']
        for model, label in MODELS:
            cells = [lookup[model, arm] for arm in arms]
            text.append('| ' + label + ' | ' + ' | '.join(
                f"{row['mean_display_2dp']} ± {row['sample_sd_display_2dp']}" for row in cells) + ' |')
        text.append('')
    text += [
        '## Scope and interpretation', '',
        '- Panel A includes full-real training, synthetic-only training, synthetic-pretrained transfer and matched real-pretrained continuation.',
        '- Panel B mixtures fill each real subset to the full predictor-training budget with synthetic samples; they do not mean adding an equally sized synthetic subset.',
        '- Table I shows 32 of the 44 main model-condition groups. The complete main design has 11 conditions × four regressors × three seeds = 132 evaluations. Eight additional seed-11 evaluations are supplemental and are absent from this CSV; they do not have a three-seed SD.',
        '- The four test identifiers are EP88 (588 windows), EP93 (703), EP94 (721) and EP97 (767). Seed SD measures variation between fitted predictors; it is not a participant-level confidence interval. Pyramidal uses LAST checkpoints and the other regressors use BEST.',
        '- The generator already used 9,656 real inner-training examples. Predictor 10%/20% fractions are not equivalent savings in total data acquisition. The same test partition had prior A/B exposure, update/epoch budgets differ, and only one generator checkpoint/bank and one partition were studied.',
        '- The approved manuscript retains a protocol wording omission: five head epochs use `1e-4`, followed by full fine-tuning at `1e-5`; synthetic transfer permits 500 full epochs plus the five head epochs, while real continuation matches the corresponding actual full-stage budget. See the [numerical audit](../audit/NUMERICAL_AUDIT.md) before reusing the protocol description.', '',
        '## Traceability and checks', '',
        'The [frozen summary](../artifacts/c_icee_frozen_test_v1/summary.json) is the numeric authority. '
        'The [cell evidence](../provenance/table_evidence.json) supplies all original record paths, complete-file SHA256 hashes, '
        'unrounded source values and aggregation formulas. The [140-run inventory](../provenance/experiment_inventory.csv) '
        'also identifies checkpoint policies and source training reports. CSV paths are relative to the repository root; '
        '`summary_json_pointer` and `evidence_json_pointer` are JSON Pointers within those files.', '',
        'The numeric CSV columns retain the saved Python float representations. The two `*_display_2dp` columns are the '
        'publication rounding. The SD is `sqrt(sum((x - mean(x))**2) / (n - 1))` with `n=3`; '
        'test-coordinate RMSE is computed within each run before seed aggregation.', '',
        'From the repository root:', '',
        '```console',
        'python tools/verify_numbers.py',
        'python tools/export_results.py --check',
        '```', '',
        'The second command checks both this README and the CSV against audited saved metadata. To regenerate these '
        'two packaging files after an explicitly approved source update, run `python tools/export_results.py --write`. '
        'The helper uses only the Python standard library; it does not read EEG, load checkpoints, train, generate signals or reevaluate the test set.', '',
        'These saved-result checks and paper reconstruction are separate from actual research reproduction. '
        'See the [research reproduction guide](../docs/REPRODUCE_RESEARCH.md) for external data, exact splits, '
        'generator/pretrained weights and CUDA prerequisites. No new experimental result is introduced by this export.', '',
    ]
    return out.getvalue(), '\n'.join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1], help='Read-only source root')
    parser.add_argument('--output-dir', type=Path, help='Results directory; defaults to ROOT/results')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Read-only byte check of both results outputs (the default)')
    mode.add_argument('--write', action='store_true', help='Write packaging exports instead of checking them')
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output_dir.resolve() if args.output_dir else root / 'results'
    csv_text, readme_text = render(root)
    if args.write:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'main_results.csv').write_text(csv_text, encoding='utf-8', newline='\n')
        (output / 'README.md').write_text(readme_text, encoding='utf-8', newline='\n')
    else:
        need((output / 'main_results.csv').read_bytes() == csv_text.encode('utf-8'), 'Reader-facing CSV bytes differ from saved metrics')
        need((output / 'README.md').read_bytes() == readme_text.encode('utf-8'), 'Results README bytes differ from audited export')
    print(json.dumps({'status': 'passed', 'table_I_rows': 32, 'seeds_per_row': 3,
                      'mean_and_sd_source': 'exact stored final-summary values',
                      'new_test_evaluations': 0, 'new_model_inferences': 0, 'new_eeg_reads': 0}, indent=2))


if __name__ == '__main__':
    main()
