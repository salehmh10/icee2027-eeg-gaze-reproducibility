# Claims, tables and evidence

The final authority is [summary.json](../artifacts/c_icee_frozen_test_v1/summary.json), linked to the [frozen roster](../artifacts/c_icee_frozen_test_v1/frozen_manifest.json), whose original SHA256 is `84e860dcef01745d7b1c85d9febba77c0ed817af90b7b230cda83c403afdad32`. Earlier partial reports are not used as result authority.

| Paper element | Evidence and reproducible operation |
| --- | --- |
| Table I: 32 mean/SD cells | The three original records for each cell, coordinate RMSE in mm, arithmetic mean and sample SD (`ddof=1`), rounded to two decimals |
| Table II: 10 numeric cells | Saved matched-training signal comparison and derived signal interpretation; no new waveform computation |
| Figure 2: 36 plotted points | Main aggregate means/SDs for five real-only fractions, three mixtures and synthetic-only across four regressors |
| Supplemental findings | Eight seed-11 records kept separate; no three-seed SD inferred |
| 48/48 and 12/12 descriptive comparisons | Paired saved per-identifier metrics across seeds, with identifiers/repeated runs explicitly distinguished from independent people |
| Architecture and protocol numbers | Original G8 configuration/model report, production dataset manifest, frozen protocol and source training reports |

Every numeric cell, source pointer, formula and original complete-file SHA256 is in [table_evidence.json](../provenance/table_evidence.json). The [experiment inventory](../provenance/experiment_inventory.csv) identifies all 140 runs and their group, seed, checkpoint policy and source record. Run `python tools/verify_numbers.py` from the package root to recompute these comparisons using saved JSON only. Embedded `record_sha256` fields use their original signing convention and are **not** substitutes for the SHA256 of the complete record file.

Pyramidal uses LAST checkpoints; the other models use BEST as established in the frozen protocol. The limited-data comparisons do not match scheduled optimizer-update budgets. The generator used 9,656 real windows, even when a predictor saw only 10% real data. Signal evidence is matched to the generator's training reference, not a held-out fidelity or privacy experiment. The test was previously used in A/B; freezing this roster did not undo that exposure.

The [numerical audit](../audit/NUMERICAL_AUDIT.md) also identifies the overly broad manuscript statement on learning rates and epoch caps. This is recorded as an unresolved wording correction, not concealed by changing the source or provenance hashes.
