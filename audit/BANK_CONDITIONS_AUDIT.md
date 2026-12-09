# Independent G8 production-bank and conditioning audit

Audit date: 2026-12-09. Selected bank: `g8_memory_epoch_032_euler_100/best_flow`.

The frozen production conditions and the locally available production EEG bank pass this audit. All 56 checks passed with no hash mismatches. This finding confirms the saved bank identity, conditioning allocation and split lineage; it does not establish that the complete research pipeline can be rerun from this repository. The conditions and EEG arrays remain external to the released package.

The machine-readable [bank_conditions_audit.json](../provenance/bank_conditions_audit.json) records each check and 107 exact evidence paths, with 101 full-file SHA256 digests recomputed from original files. Of these evidence paths, 82 are packaged and their bytes match the originals. The audit distinguishes observed local bytes, packaged copies, missing canonical paths, and historical declarations. No per-row coordinates or identity mappings were copied into this audit output.

## What was directly observed

The selected `conditions.npz` exists in the original workspace and contains 13,793 rows. It is 1,216,120 bytes and has SHA256:

`9f2e926c1efc5212fea38bb21aba0f770454589da53880cd97813e4ae2b977f6`

All three files are byte-identical, including row order:

- `artifacts/c_generator_g8_production_v1/g8_memory_epoch_032_euler_100/best_flow/conditions.npz`
- `artifacts/c_generator_g6_sampling_v1/production/g6_epoch_030_euler_100/milestone_epoch_030/conditions.npz`
- `artifacts/c_synthetic_banks_v1/n13793/conditions.npz`

Small-array inspection used `numpy.load(..., allow_pickle=False)` on the selected G8 condition file and the two saved split files. The exact array-level findings are:

| Check | Observed result |
| --- | --- |
| Total condition rows | 13,793 |
| Unique source indices / unique TRAIN positions | 9,656 / 9,656 |
| Additional repeated conditions | 4,137 |
| Source multiplicity | 5,519 occur once; 4,137 occur twice |
| Occurrence labels | 9,656 zeros; 4,137 ones; correctly follow first/second occurrences in shuffled order |
| Source-index mapping | Every `source_index` equals `inner_train[train_position]` |
| Source coverage | Unique source indices equal the complete inner TRAIN set |
| Inner validation / inner test overlap | 0 / 0 |
| Outer validation / outer test / outer excluded overlap | 0 / 0 / 0 |
| Repeated-row fields | Source, subject, stimulus and both gaze arrays remain exactly equal |
| Gaze normalization | Exact float32 equality with the frozen TRAIN mean/std transformation; maximum absolute error 0 |
| Subject mapping | Every subject label/index agrees with the frozen normalization map; 20 published labels |
| Allocation/order | Metadata-only seeded allocation reconstruction matches every saved `train_position` |

The 13,793 rows are shuffled. They are not a block of 9,656 unique rows followed by a block of 4,137 repeats. The 4,137 top-up rows repeat conditioning tuples, not observed real EEG waveforms. No claim of distinct gaze coordinates is made: “unique conditions” here follows the original source-row identity, with its gaze and subject label.

The condition builder uses measured continuous `(x, y)` values and the published subject label. Nominal stimulus cells are used to balance the top-up allocation; `stimulus_index` is not fed as a generator conditioning input. Static code inspection confirms that G8 sampling receives `xy_normalized` and `subject_index`: [condition construction](../src/eeg_gaze/c_synthetic_banks.py) and [G8 production](../src/eeg_gaze/c_generator_g8_production.py). Reconstructing the allocation from the observed TRAIN metadata, condition seed 20261118, largest remainders, selection without replacement and final shuffle exactly reproduced all saved positions. No noise, EEG or model output was generated for this check.

The production EEG file also exists locally. A full streaming SHA256 over its bytes and a separate NPY-header read gave:

| Property | Observed value |
| --- | --- |
| Path | `artifacts/c_generator_g8_production_v1/g8_memory_epoch_032_euler_100/best_flow/bank/eeg.npy` |
| File bytes | 3,531,008,128 |
| Shape | `(13793, 128, 500)` |
| Dtype / order | float32 / C order |
| NPY header/data offset | version 1.0 / 128 bytes |
| SHA256 | `117c4410f1744fa37a922cb1bb4fad3bfb22c654c7598e00415c414c832cc852` |

The length equals 128 header bytes plus `13793 * 128 * 500 * 4` payload bytes. The observed digest equals the production summary and downstream full-augmentation bank binding. No numerical EEG payload was loaded into an array or evaluated; hashing read the file as binary bytes. The source dataset and normalization metadata state 500 Hz, channels E1–E128, omission of Cz, and original-archive EEG units. Those unit/channel statements are saved provenance, not properties inferred from the NPY header.

## TRAIN-only split and normalization lineage

The small saved split arrays were opened. Inner TRAIN/validation/test contain 9,656 / 2,051 / 2,086 distinct rows and form a disjoint, exact partition of the 13,793 outer-TRAIN rows. Production conditioning covers only the 9,656 inner-TRAIN rows. The outer validation, test and excluded sets contain 3,009 / 2,779 / 1,883 rows; none contributes a production condition.

The [inner split validation certificate](../artifacts/c_generator_split_v1/validation.json) records an accepted within-recording generator split, not an internally subject-disjoint split. Its 20 published identity labels do not establish 20 verified distinct biological persons; the certificate records 18 identity components. This audit checks the saved index relationships and bound certificates, not the original raw-signal overlap or biological identity analysis.

The [normalization artifact](../artifacts/c_generator_normalization_v1/normalization.json) declares a fit on the same 9,656 inner-TRAIN rows and zero held-out signal rows. Its full-file digest matches the G8 training contract. Every saved condition satisfies exactly:

```python
((xy_pixels - normalization['xy_mean']) / normalization['xy_std']).astype(float32)
```

This is direct verification of the saved condition transformation. The raw source archive was not opened, so the original measured gaze values and original normalization fit were not independently recomputed. The archive digest remains recorded provenance. The shared G6 and G8 contracts have identical split-input and normalization bindings.

## Checkpoint 32, Euler 100 and the 500-case development panel

The [production manifest](../artifacts/c_generator_g8_production_v1/g8_memory_epoch_032_euler_100/best_flow/manifest.json), [training result](../artifacts/c_generator_g8_training_v1/g8_memory/result.json), [500-case sampling manifest](../artifacts/c_generator_g8_sampling_v1/validation/g8_memory/best_flow/manifest.json) and [signal-comparison report](../artifacts/c_generator_g8_validation_v1/g8_memory/report.json) agree on the following saved history:

- Initialization uses the G6 epoch-30 checkpoint, recorded SHA256 `a2461e591afaf44510e861e05f80428c5eaca18640300b452fe98d1e2139e140`.
- The selected G8 memory checkpoint is epoch 32, recorded SHA256 `6c9575cb9f93db53d1f802841d589be65e95aff5eaa4902154fb6e1fc4efd768`.
- The complete saved 40-epoch history has its minimum validation flow MSE at epoch 32: `0.2566310780977459`; the standalone history and embedded result history are exactly equal.
- Production and panel contracts match all 12 required identity/protocol fields: variant, epoch, checkpoint path/digest, training signature/contract, reference digest, sampling steps, batch size, precision, sampler and clipping. Both specify explicit Euler with 100 updates, batch size 4, float32 and no signal clipping.
- The production initial-noise seed is 20261117. Its recorded per-row noise policy is `PCG64 SeedSequence([initial_seed, bank_row])`, matching G6. Noise/model execution was not repeated.
- The saved development sampling and comparison are complete for 500 cases. Both the panel source indices and reference indices map exactly to inner-validation positions; they have no overlap with production conditions or the outer validation/test/excluded sets. These checks inspect the saved comparison metadata, not the absent panel NPZ/EEG arrays.
- The comparison report is exactly the selected candidate in the comparison summary, its canonical digest is valid, and its recorded bank/checkpoint identities match the panel and production contracts. The saved generation time is `672.2000000000407` seconds per 500 cases. The production manifest binds this precise panel/comparison evidence.

Canonical contract signatures were recomputed, separately from full-file hashes. The production signature is `689a4b2a127149c4ecb30b871f2a1d22ada9f19894fe54b6f23f685a568e8fc9`; the panel signature is `15ebcd0102f7b5176efbf3f0547aaa631c0807d63d3ade0aaba0fa5990be9f82`; the comparison signature is `b063464a5bbfd798a2a600b3c0dfc89a99a37b2c3bd8149dbe2cc31db0850ba1`.

The memory variant was explicitly selected after the recorded signal comparison. Epoch 32 is the saved flow-loss minimum; that fact does not make it an automatically established best checkpoint for every scientific metric. The panel/production selection declares no predictor-utility evaluation. Historical `test_accessed: false` fields are preserved declarations; this audit independently checks saved index exclusion but does not recreate an original runtime trace.

The [frozen paper roster](../artifacts/c_icee_frozen_test_v1/frozen_manifest.json) names `g8_memory_epoch032`, 13,793 rows, Euler 100. The [full-augmentation manifest](../artifacts/c_full_augmentation_utility_v1/manifest.json) resolves that bank name to the observed production EEG digest, condition digest, checkpoint digest and production signature. The separate [numerical audit](NUMERICAL_AUDIT.md) checks all 140 frozen predictor records and their result tables.

## Exact evidence hashes

All paths below are relative to the original project and preserved unchanged when packaged. “External” means the file is not included in Git; it does not mean absent locally. Full evidence and hash-to-manifest pointers are in the JSON audit.

| Evidence | Original full-file SHA256 | Availability |
| --- | --- | --- |
| [Production manifest](../artifacts/c_generator_g8_production_v1/g8_memory_epoch_032_euler_100/best_flow/manifest.json) | `1948f3242f331d5e1a5046eae2918aaab0bfa62bf143ff50ff6afba08f3fcc1f` | Packaged, original bytes match |
| [Production summary](../artifacts/c_generator_g8_production_v1/g8_memory_epoch_032_euler_100/best_flow/summary.json) | `a00fdee9c534d954575379b4729329083232c790b65613021229021edda4f32b` | Packaged, original bytes match |
| Inner split indices: `artifacts/c_generator_split_v1/indices.npz` | `a263a4df9bffc19a4a9fd68f6d5700fefa9d5f8b2ef931bb915ca79685e548a4` | External, observed locally |
| Outer split indices: `artifacts/a0_20261022/split_indices.npz` | `75e72eeb2e9ed6b64b132081cd509fa7f85a959bce73f7f3f44078bb50449922` | External, observed locally |
| [TRAIN normalization](../artifacts/c_generator_normalization_v1/normalization.json) | `171f2e12ea36d14eb0f759794165a19a9d61b20dd0d3d8f5b67809cb3836e105` | Packaged, original bytes match |
| [G8 training history](../artifacts/c_generator_g8_training_v1/g8_memory/history.json) | `247b3a6885060672c7a31e01fe9d0bc773f0946ea9b0acd77a17b37d99d3084b` | Packaged, original bytes match |
| [500-case sampling manifest](../artifacts/c_generator_g8_sampling_v1/validation/g8_memory/best_flow/manifest.json) | `e503216c306c7c0d48c64ee93c2a0b7f84a2a7fe35ffd72d6306827e4e64c10f` | Packaged, original bytes match |
| [500-case sampling summary](../artifacts/c_generator_g8_sampling_v1/validation/g8_memory/best_flow/summary.json) | `6b57d66fd841434720041f2f3dc4b6e285b9f3ab9ba34ec7fc79613773a5a3b1` | Packaged, original bytes match |
| [Signal-comparison manifest](../artifacts/c_generator_g8_validation_v1/manifest.json) | `e50c674603313e2d8657d42c3f1cf224af4acdbdd3aec12cf21a9372ec6a1f79` | Packaged, original bytes match |
| [Memory signal report](../artifacts/c_generator_g8_validation_v1/g8_memory/report.json) | `c4d36a0b9d9663f10f678ef5c01668de5063d024e283038547af80b249d3d95c` | Packaged, original bytes match |

## Remaining limitations and release boundary

The production conditioning arrays and EEG bank are locally present and byte-verified. They remain external to this repository; the conditioning arrays include real-derived continuous gaze and subject metadata. A public clone contains the preserved metadata, code, summaries, hashes and audit, not these arrays.

The shared condition-builder manifest `artifacts/c_synthetic_banks_v1/n13793/manifest.json` remains external because it contains inherited row-level panel mappings; its observed hash and bindings are retained in the JSON audit. The nine additional condition/panel metadata files are packaged without copying any conditioning arrays.

The G6 epoch-30 checkpoint, selected G8 epoch-32 checkpoint, G6 `feature_reference.npz`, and selected 500-case panel `conditions.npz` and `bank/eeg.npy` are absent at their recorded canonical paths. Their historical hashes are preserved in the JSON. This audit does not assert that no copy exists elsewhere. The historical overlap-edge NPZ is present but outside this selected audit and was not opened. Missing checkpoints and panel/reference arrays prevent an independently verified end-to-end research replay here.

The raw archive was not accessed, no checkpoint was loaded, and no training, inference, EEG generation, new signal comparison or held-out evaluation was run. One bank/checkpoint, the generator's requirement for 9,656 real TRAIN examples, unequal update budgets, prior A/B test exposure and the limited causal/ablation controls remain unchanged. This check makes no new privacy or generalization claim.

The separate manuscript learning-rate/epoch-cap omission remains documented in [NUMERICAL_AUDIT.md](NUMERICAL_AUDIT.md); bank verification does not resolve that prose issue. The package can accurately describe this as a verified saved-bank identity and conditioning audit with external research prerequisites, rather than a verified complete research rerun.
