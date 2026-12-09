# Saved main results

These are the Table I results from the verified manuscript in [`paper/icee2027_manuscript_v5`](../paper/icee2027_manuscript_v5/main.tex). The CSV contains 32 model-condition rows, with the full-precision means and sample standard deviations stored in the authoritative frozen summary. Lower test coordinate RMSE is better.

[Download/view main_results.csv](main_results.csv). Each row also includes all three per-seed values, a pointer and original SHA256 for the summary, and a pointer to the cell-level record evidence.

All values below are coordinate RMSE in millimeters, mean ± sample SD over predictor seeds 11, 22 and 33. The sample SD uses `ddof=1`. Every run scores the same 2,779 real test windows without calibration.

## Panel A: Full-budget training and continuation

| Regressor | Full real | Synthetic only | Synthetic -> real | Real -> real |
| --- | ---: | ---: | ---: | ---: |
| Pyramidal CNN | 61.71 ± 0.72 | 74.60 ± 2.14 | 59.30 ± 0.18 | 62.15 ± 0.38 |
| SF-Raw | 58.22 ± 0.39 | 65.83 ± 3.97 | 58.78 ± 0.61 | 58.33 ± 0.35 |
| TCNet without TCN | 54.88 ± 1.06 | 60.97 ± 0.35 | 54.39 ± 0.88 | 53.42 ± 0.49 |
| Population readout | 58.27 ± 0.37 | 63.71 ± 0.62 | 57.63 ± 0.32 | 57.83 ± 0.44 |

## Panel B: Limited real data and synthetic supplementation

| Regressor | 10% real | 10% real + synthetic | 20% real | 20% real + synthetic |
| --- | ---: | ---: | ---: | ---: |
| Pyramidal CNN | 103.84 ± 7.53 | 70.63 ± 0.84 | 74.05 ± 7.77 | 70.10 ± 0.11 |
| SF-Raw | 67.27 ± 3.89 | 63.62 ± 3.25 | 64.92 ± 2.79 | 63.17 ± 2.52 |
| TCNet without TCN | 66.02 ± 1.22 | 60.41 ± 0.42 | 62.08 ± 0.61 | 59.95 ± 0.87 |
| Population readout | 71.63 ± 1.74 | 62.29 ± 0.19 | 67.05 ± 1.07 | 61.53 ± 0.10 |

## Scope and interpretation

- Panel A includes full-real training, synthetic-only training, synthetic-pretrained transfer and matched real-pretrained continuation.
- Panel B mixtures fill each real subset to the full predictor-training budget with synthetic samples; they do not mean adding an equally sized synthetic subset.
- Table I shows 32 of the 44 main model-condition groups. The complete main design has 11 conditions × four regressors × three seeds = 132 evaluations. Eight additional seed-11 evaluations are supplemental and are absent from this CSV; they do not have a three-seed SD.
- The four test identifiers are EP88 (588 windows), EP93 (703), EP94 (721) and EP97 (767). Seed SD measures variation between fitted predictors; it is not a participant-level confidence interval. Pyramidal uses LAST checkpoints and the other regressors use BEST.
- The generator already used 9,656 real inner-training examples. Predictor 10%/20% fractions are not equivalent savings in total data acquisition. The same test partition had prior A/B exposure, update/epoch budgets differ, and only one generator checkpoint/bank and one partition were studied.
- The approved manuscript retains a protocol wording omission: five head epochs use `1e-4`, followed by full fine-tuning at `1e-5`; synthetic transfer permits 500 full epochs plus the five head epochs, while real continuation matches the corresponding actual full-stage budget. See the [numerical audit](../audit/NUMERICAL_AUDIT.md) before reusing the protocol description.

## Traceability and checks

The [frozen summary](../artifacts/c_icee_frozen_test_v1/summary.json) is the numeric authority. The [cell evidence](../provenance/table_evidence.json) supplies all original record paths, complete-file SHA256 hashes, unrounded source values and aggregation formulas. The [140-run inventory](../provenance/experiment_inventory.csv) also identifies checkpoint policies and source training reports. CSV paths are relative to the repository root; `summary_json_pointer` and `evidence_json_pointer` are JSON Pointers within those files.

The numeric CSV columns retain the saved Python float representations. The two `*_display_2dp` columns are the publication rounding. The SD is `sqrt(sum((x - mean(x))**2) / (n - 1))` with `n=3`; test-coordinate RMSE is computed within each run before seed aggregation.

From the repository root:

```console
python tools/verify_numbers.py
python tools/export_results.py --check
```

The second command checks both this README and the CSV against audited saved metadata. To regenerate these two packaging files after an explicitly approved source update, run `python tools/export_results.py --write`. The helper uses only the Python standard library; it does not read EEG, load checkpoints, train, generate signals or reevaluate the test set.

These saved-result checks and paper reconstruction are separate from actual research reproduction. See the [research reproduction guide](../docs/REPRODUCE_RESEARCH.md) for external data, exact splits, generator/pretrained weights and CUDA prerequisites. No new experimental result is introduced by this export.
