# Exact data, split and external weights

The package contains result summaries and evidence, not raw EEG, gaze arrays, split arrays, model tensors or synthetic banks. [external_artifacts.json](../provenance/external_artifacts.json) identifies omitted inputs by original path, recorded SHA256, availability observation, provenance and acquisition route. A recorded checksum is not a claim that a missing file was rehashed during packaging.

## EEGEyeNet and the exact partition

Obtain the minimally processed absolute-position archive through the official [EEGEyeNet data collection](https://doi.org/10.17605/OSF.IO/KTV7M), using its applicable data terms and attribution. The exact research input is `Position_task_with_dots_synchronised_min.npz`, SHA256:

```text
d7cba573c392b1824003faca73bfb4ef09b460f3e5bc44e2ca75c9d9e2526dbd
```

Another release or recompressed archive is not byte-identical. If the official distribution does not provide this exact archived derivative, request the exact authorized derivative and transformation provenance from the authors; do not silently substitute or relax hash checks. See [third-party notices](../THIRD_PARTY_NOTICES.md) for the dataset's declared CC BY 4.0 terms, separate from the MIT code license.

The retained outer partition has 13,793 train, 3,009 validation and 2,779 test windows. It is a derived audited partition, not asserted to be the original benchmark partition. Exact loader proofs under `artifacts/a0_20261022/` are external: `split_manifest.json`, `split_indices.npz`, `sample_source_mapping.json`, `source_records.json`, `source_identity_evidence.json`, `deduplication_certificate.json`, `overlap_window_edges.npz`, `overlap_summary.json`, and `validation.json`. Their hashes are preserved in the frozen manifest and external catalog. In particular, `split_indices.npz` is `75e72eeb2e9ed6b64b132081cd509fa7f85a959bce73f7f3f44078bb50449922`.

Request these exact files from the authors or their authorized archive. Source mappings/conditions include row-level coordinates and identifiers, so they were not automatically tracked in Git. The generator's stored feasible assignment and normalization identify 9,656 inner-training windows; rerunning a MILP splitter can produce a different feasible assignment. The saved assignment, inner split and normalization must be recovered and checked. Split-building/validation source is retained for inspection, but recovery was not performed and the original split was not overwritten.

## Generator, bank and predictor dependencies

| Required artifact | Original identity and SHA256 |
| --- | --- |
| G6 initialization | `artifacts/c_generator_g6_training_v1/g6/milestone_epoch_030.pt`: `a2461e591afaf44510e861e05f80428c5eaca18640300b452fe98d1e2139e140` |
| Selected G8 memory | `artifacts/c_generator_g8_training_v1/g8_memory/best_flow.pt`, epoch 32: `6c9575cb9f93db53d1f802841d589be65e95aff5eaa4902154fb6e1fc4efd768` |
| G8 production EEG | `bank/eeg.npy` under the selected production directory: `117c4410f1744fa37a922cb1bb4fad3bfb22c654c7598e00415c414c832cc852` |
| Production conditions | `conditions.npz`, inherited from G6: `9f2e926c1efc5212fea38bb21aba0f770454589da53880cd97813e4ae2b977f6` |

Both G6/G8 checkpoint paths were absent on the inspected local drive. Their hashes come from saved manifests; no public download URL exists in the evidence. Request authorized copies from the authors. The frozen roster and [experiment inventory](../provenance/experiment_inventory.csv) identify all 140 selected predictor checkpoints, including LAST versus BEST policy. Archive-location strings in records are provenance, not public download links.

The 13,793-row production bank contains only 9,656 unique conditioning rows plus 4,137 repeats. Research generation additionally verifies G6/G8 source snapshots, predecessor manifests, feature-reference tensors, original condition files and the completed 500-case G8 development panel. The external catalog includes those dependencies. Supplying only `best_flow.pt` does not satisfy the existing production preflight. A generated bank is not presumed privacy-safe.

## Image-pretrained weights

Obtain `config.json` and `model.safetensors` from the immutable revision `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3` of [google/vit-base-patch16-224](https://huggingface.co/google/vit-base-patch16-224/tree/3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3). Exact download URLs, file sizes, SHA256 and upstream licensing evidence are preserved in [weights_manifest.json](../provenance/pretrained/weights_manifest.json). The weight SHA256 is `1cea07110a4a47edc51420b2dda6f3b8b58e7256e8f44b4ea6aa9696162ccb5d`; config SHA256 is `abdf73cc4ce79495a83f32a8c9265daa7a1363f5a3efa4704c88a6e7f45ad19d`. These files are not downloaded automatically.

## Verify a recovered file without loading it

Create a JSON mapping in an ignored local directory, for example `.build/external-map.json`:

```json
{
  "artifacts/c_generator_g8_training_v1/g8_memory/best_flow.pt": "/your/authorized/archive/best_flow.pt"
}
```

Then run:

```sh
python tools/verify_external.py --mapping .build/external-map.json
```

This streams SHA256 for only the supplied candidate files. It does not deserialize weights, parse EEG, download anything or automatically follow recorded absolute paths. A subset passing does not certify all missing research inputs. `--list` shows catalog identities without reading any external file.

## Independent bank-condition verification before public release

The [bank audit](../audit/BANK_CONDITIONS_AUDIT.md) and [machine-readable evidence](../provenance/bank_conditions_audit.json) record read-only checks of the existing local condition arrays and a streamed SHA256 of the selected EEG bank. They confirm 13,793 rows, 9,656 unique training sources and 4,137 repetitions, exact membership in the stored generator TRAIN partition, no validation/test source overlap, and the production condition/EEG hashes listed above.

This improves the earlier packaging observation: the selected EEG bank and condition arrays were actually checked locally, while G6/G8 weights and development-panel arrays remain absent at their canonical paths. It does not make the external arrays part of this repository or establish full replay. Public `tools/verify_bank_conditions.py` validates the saved audit and the packaged metadata hashes; full external byte checks require the authorized files.

The standalone Word template is also external in the public export; its identity and authorized acquisition route are described in [WORD_TEMPLATE.md](WORD_TEMPLATE.md).
