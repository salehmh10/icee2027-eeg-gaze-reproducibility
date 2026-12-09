# Research rerunning: separate from paper reconstruction

**Full research reproduction was not run or certified.** This guide identifies original commands, source/configuration closure and exact missing inputs. The verified route for readers without data or GPU is [paper reconstruction](BUILD_PAPER.md).

First recover and hash-check the inputs in [DATA_AND_WEIGHTS.md](DATA_AND_WEIGHTS.md), then recreate an isolated compatible [GPU environment](ENVIRONMENT.md). Work in a separate research workspace; original commands write/resume runs and some preflights create locks or reports. Never point them at the preserved research tree or this immutable evidence package. Commands below are an execution map for a future authorized rerun, not commands executed while packaging.

## Original execution map

| Stage | Original sources/configuration | Required context |
| --- | --- | --- |
| Exact outer split | `scripts/data/a0_05_build_clean_split.py`, `a0_05b_validate_clean_split.py` | Raw archive and complete A0 source identity/overlap proofs; recover existing exact split first |
| Inner generator split/normalization | `scripts/data/c_00a_build_generator_split.py`, `c_00b_validate_generator_split.py`, `c_01_fit_generator_normalization.py` | Stored feasible assignment, 9,656 inner train, original normalization; a new optimizer solution is not the saved split |
| G6 precursor | `scripts/c_22_train_g6.py`, `configs/c_generator_g6_training_v1.json` | G6 starts from fresh initialization, reuses G5 implementation code; recover epoch-30 checkpoint for the documented G8 initialization |
| G8 memory | `scripts/c_35_train_g8.py`, `configs/c_generator_g8_training_v1.json` | G6 epoch 30, feature references, exact train split and source snapshots; select memory variant only |
| Selected bank | `scripts/c_39_build_g8_bank.py` | G8 best flow epoch 32, predecessor metadata, conditions, validation panel and quality proofs; 100 Euler steps |
| Synthetic predictors | `scripts/c_40_train_g8_predictors.py`, `c_41_train_g8_all_predictors.py` | Four original architectures, G8 bank, protocol normalization and image weights |
| Ratios and controls | `scripts/c_14_train_ratios_compatible.py`, `c_45_train_g8_extended_ratios.py`, `c_46_resume_g8_with_real_controls.py` | Exact stored real subsets and conditions; no reshuffling to a different split |
| Transfer/continuation | `scripts/c_68_g8_head_warmup.py`, `configs/c_g8_head_warmup_v1.json` | Five head epochs, separate head/full rates, saved matched continuation budgets |
| Predictor replications | `scripts/c_71_predictor_replications.py`, `configs/c_replication84_v1.json` | Prepare/check/run state machine; existing sources and config registries verified first |
| Supplemental augmentation | `scripts/c_64_train_full_augmentation.py`, `c_65_resume_full_augmentation.py` | Seed-11 supplements, separately labelled; no three-seed claims |
| Frozen evaluation | `scripts/c_74_icee_frozen_test.py`, `c_74_icee_frozen_test_compatible.py` | Exact frozen roster, all selected checkpoint hashes and A0 validation; would constitute a new test evaluation |
| Signal comparison | `scripts/c_69_audit_full_banks.py` and `c_full_bank_signal_*` | Original entry point includes G8 and Zuna; not a ready G8-only rerun command |

Historical full-real controls also use `scripts/a_04_train_baseline_500.py` plus its continuation/development runner, the Part B finalist runner, and direct-full Route 1/4 entry points. `a_05_run_cnn_suite.py` is retired. Their source reports and checkpoint hashes in the frozen roster are authoritative; an arbitrary new baseline run is not a substitute.

For G8, the original CLI supports the following sequence, only after the external prerequisites are recovered in the isolated research workspace:

```text
python scripts/c_35_train_g8.py --preflight-only --variant g8_memory
python scripts/c_35_train_g8.py --manual-run --variant g8_memory
python scripts/c_39_build_g8_bank.py --preflight-only
python scripts/c_39_build_g8_bank.py --manual-run
```

G8 memory completed 40 epochs and selected epoch 32 by monitored inner-validation flow MSE. The model uses one fixed production bank, and predictor seeds are 11/22/33. Read [experiment_inventory.csv](../provenance/experiment_inventory.csv) for each exact arm, original report, selected checkpoint and settings instead of inferring the roster from current defaults. Pyramidal evaluates LAST; other regressors evaluate BEST. Full reruns may differ because hardware, floating point, AMP skips and stopping behavior affect trajectories.

## Filesystem and hash constraints

Scripts commonly derive the root from their location, but original configurations/certificates embed the author's `D:` archive path and some restore metadata refer to an `F:` archive. The original data validation binds exact path/config/source bytes. Editing paths in frozen configs and recomputing their hashes would change the experiment contract. This package does not do that.

Two honest future routes exist: restore an isolated author-compatible filesystem with the exact original files, or develop a separate relocation layer with an explicit old/new-path map and its own validation. The latter has not been implemented or validated here and must not be presented as an equivalent replay. The separate [external checksum helper](../tools/verify_external.py) solves acquisition verification without pretending to solve runtime relocation.

The production preflight checks G6/G8 source-snapshot directories and development-panel/quality artifacts. Full replication also hashes registry-only historical sources. The [dependency audit](../audit/DEPENDENCIES.md) and [machine inventory](../audit/dependencies.json) explain why these dependencies are included or external. Optional historical branches remain unchanged; no unrelated datasets, Zuna bank or unlicensed EEGViT source tree is included.

## Evaluation compatibility and scientific scope

The additive compatible evaluator handles NumPy Unicode subject metadata in 12 historical checkpoints while retaining `weights_only=True`, mmap, hash checks and a narrow NumPy allowlist. Both original and compatibility sources are preserved. Do not replace the guard with unrestricted pickle deserialization or overwrite original source hashes.

The protocol wording discrepancy on learning rates/epoch caps is documented in [the numerical audit](../audit/NUMERICAL_AUDIT.md). Saved source reports define actual executed settings. No new training, generation, checkpoint inference or held-out evaluation was used to resolve it.

The same test was previously used during A/B; a new rerun cannot make it an unseen test. One bank/checkpoint/split, imperfect biological identity information, differing update budgets, absent causal/architectural controls, retained ocular signals and training-reference signal metrics remain limitations. Reproducing the saved result does not establish privacy or a stronger causal claim.
