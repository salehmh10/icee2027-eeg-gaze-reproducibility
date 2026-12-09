# Code and experiment guide

Start with the [paper](../paper/icee2027_manuscript_v5/ICEE2027_Manuscript.pdf) and [saved results](../results/README.md). The files below are preserved research sources; browsing them needs no data. Executing training/evaluation requires the separate [research environment and inputs](REPRODUCE_RESEARCH.md).

| Component | Read the implementation | Original entry point / configuration |
| --- | --- | --- |
| G8 velocity model and memory | [c_generator_g8_model.py](../src/eeg_gaze/c_generator_g8_model.py) | [G8 training](../scripts/c_35_train_g8.py), [configuration](../configs/c_generator_g8_training_v1.json) |
| G6 initialization precursor | [c_generator_g6_model.py](../src/eeg_gaze/c_generator_g6_model.py) | [G6 training](../scripts/c_22_train_g6.py), [configuration](../configs/c_generator_g6_training_v1.json) |
| Sampling and production bank | [G8 sampling](../src/eeg_gaze/c_generator_g8_sampling.py), [production](../src/eeg_gaze/c_generator_g8_production.py) | [Bank builder](../scripts/c_39_build_g8_bank.py) |
| Predictor training | [Utility training](../src/eeg_gaze/c_g8_utility_training.py) | [Four-predictor runner](../scripts/c_41_train_g8_all_predictors.py) |
| Data fractions / matched real controls | [Ratio training](../src/eeg_gaze/c_g8_ratio_training.py), [control training](../src/eeg_gaze/c_g8_real_control_training.py) | [Extended ratios](../scripts/c_45_train_g8_extended_ratios.py), [real controls](../scripts/c_46_resume_g8_with_real_controls.py) |
| Transfer and continuation | [Head/full training](../src/eeg_gaze/c_g8_head_warmup_training.py) | [Runner](../scripts/c_68_g8_head_warmup.py), [configuration](../configs/c_g8_head_warmup_v1.json) |
| Replication protocol | [Replication runner](../scripts/c_71_predictor_replications.py) | [Replication configuration](../configs/c_replication84_v1.json) |
| Frozen held-out evaluator | [Compatible evaluator](../scripts/c_74_icee_frozen_test_compatible.py), [original evaluator](../scripts/c_74_icee_frozen_test.py) | [Frozen experiment roster](../artifacts/c_icee_frozen_test_v1/frozen_manifest.json) |
| Metrics | [Regression metrics](../src/eeg_gaze/regression_metrics.py), [frozen metrics](../src/eeg_gaze/research_final_metrics.py) | [Artificial-coordinate smoke check](../tools/smoke_metrics.py) |
| Paper assets | [Tables](../paper/icee2027_manuscript_v5/make_tables.py), [Figure 1](../paper/icee2027_manuscript_v5/make_architecture.py), [Figure 2](../paper/icee2027_manuscript_v5/make_figures.py) | [Safe build wrapper](../tools/build_paper.py) |

The four paper regressors are Pyramidal CNN, SF-Raw, TCNet without TCN, and population readout. Original model and helper imports span historical modules. The [dependency inventory](../audit/dependencies.json) describes the complete selected closure; the [experiment inventory](../provenance/experiment_inventory.csv) connects each arm to its actual configuration, training report and checkpoint digest.

Do not infer the experiment from file names alone or rerun historical `--prepare` / `--preflight` commands inside this preserved package. Some commands create state, and historical configs bind absolute paths and exact source hashes. Read the [execution map and relocation limitations](REPRODUCE_RESEARCH.md) first. The package adds verification/build utilities under `tools/` without changing the research logic.
