# Independent dependency audit

This audit parsed source and saved contracts without importing research modules, opening EEG, deserializing weights, training, generation, or test evaluation. `dependencies.json` is the machine-readable selection, with SHA256, sizes, reasons, import edges, recorded environments and external artifact identities. No original research files were changed. No applicable AGENTS.md was found in the project or its ancestor directories.

## Scope and source closure

The selected set contains **413 files** (about 6.5 MB before the parent package adds the manuscript and test records). **155 Python files** form the conservative executable import closure of the selected entry points, including lazy branches. Other source files are required as bytes by original source-hash registries. The distinction is recorded as `dependency_role`; a registry-only file is not an instruction to run its experiment.

In particular, the frozen replication contract includes hashes for earlier generator, calibration and Zuna helper files. Those local source bytes are retained for the existing registry checks. The G8/full-augmentation implementation also imports `c_zuna_predictor_utility.inspect_progress`. No Zuna third-party repository, pretrained weights, generated bank, or unrelated result collection is selected. The unlicensed EEGViT upstream snapshot is not a runtime dependency of this selection and is not selected; retain source-attribution metadata instead.

All current selected source files match every inspected recorded source hash: **zero mismatches**. Frozen evaluator source bytes match the frozen manifest. Import closure is a static audit, not proof that all paths in a complete research run are currently executable.

The Pyramidal historical entry point is `scripts/a_04_train_baseline_500.py`, which loads the continuation and development runner dynamically. `scripts/a_05_run_cnn_suite.py` is retired and must not be advertised as a runnable queue. Spatial Filter uses the Part B runner; the other historical controls use the direct-full Route 1 and Route 4 entry points. Existing files retain unrelated optional branches because removing them would alter frozen research code.

## Separate environments

The manuscript needs Python, NumPy and Matplotlib, plus a TeX installation providing IEEEtran's package requirements. The current v5 compact and detailed architecture helpers must both be included. NumPy **2.5.2** and Matplotlib **3.11.1** are recorded in the author's development lock; they are provenance, not a claim that a package index has been checked. Table generation uses the standard library. Word companion generation uses python-docx and an exact external Transitional template; generation from that input is cross-platform. The original Strict-to-Transitional conversion and faithful visual pagination review used Microsoft Word. None of these Word dependencies is needed by the PDF build.

The successful frozen test records Python **3.12.3**, NumPy **2.5.2**, torch **2.11.0+cu128**, and transformers **4.40.2**. Completed predictor replication metadata adds safetensors **0.8.0**, CUDA **12.8**, cuDNN **91900**, an NVIDIA GeForce RTX 3070 Laptop GPU with **8,589,410,304 bytes** memory, TF32 disabled, and deterministic cuDNN with benchmark disabled. Pyramidal/SF use AMP disabled; population/TCNet use AMP enabled. The original manifests state that bitwise CUDA replay is unverified.

The static import closure also contains SciPy **1.18.1**, scikit-learn **1.9.0**, threadpoolctl **3.6.0**, and XGBoost **3.4.0** from lazy historical branches; these versions come from the recorded development lock. Do not mistake that broad lock for the minimal paper environment, install TensorFlow just because an upstream reference used it, or replace the author's CUDA installation. No environment was installed or modified by this audit.

## External artifacts required for research

The raw archive is `Position_task_with_dots_synchronised_min.npz`, SHA256 `d7cba573c392b1824003faca73bfb4ef09b460f3e5bc44e2ca75c9d9e2526dbd`. Acquire it through EEGEyeNet's authorized data-distribution channel under its data terms; an MIT license for EEGEyeNet code does not authorize dataset redistribution. The frozen outer split is 13,793 train / 3,009 validation / 2,779 test and uses protocol `eegvit_subject_disjoint_identity_only_v2`. This is the project's audited split; `exact_paper_split_status: unverified` refers to recovering the earlier upstream paper's split.

The unchanged loader verifies nine A0 proofs: `split_manifest.json`, `split_indices.npz`, `sample_source_mapping.json`, `source_records.json`, `source_identity_evidence.json`, `deduplication_certificate.json`, `overlap_window_edges.npz`, `overlap_summary.json`, and `validation.json`. Their exact hashes are in the frozen manifest and audit JSON. The split manifest includes source-match gaze fields; mapping and condition files contain row/subject information. They are explicit external prerequisites pending redistribution review, not silently omitted inputs. Exact internal generator split indices/assignments and ratio selection manifests are also external. The stored feasible MILP assignment, not a newly rerun optimizer, defines the original generator split.

| Artifact | Required recorded SHA256 | Availability in this package |
| --- | --- | --- |
| G6 `g6/milestone_epoch_030.pt` | `a2461e591afaf44510e861e05f80428c5eaca18640300b452fe98d1e2139e140` | External; original local path absent during audit |
| G8 `g8_memory/best_flow.pt`, selected epoch 32 | `6c9575cb9f93db53d1f802841d589be65e95aff5eaa4902154fb6e1fc4efd768` | External; original local path absent during audit |
| G8 production `bank/eeg.npy` | `117c4410f1744fa37a922cb1bb4fad3bfb22c654c7598e00415c414c832cc852` | External synthetic EEG |
| G8/G6 production `conditions.npz` | `9f2e926c1efc5212fea38bb21aba0f770454589da53880cd97813e4ae2b977f6` | External row-level gaze/identity metadata |
| Google ViT `model.safetensors` | `1cea07110a4a47edc51420b2dda6f3b8b58e7256e8f44b4ea6aa9696162ccb5d` | External pretrained image weights |

The image checkpoint is pinned to `google/vit-base-patch16-224`, immutable revision `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3`; its exact download URL is in the audit JSON and copied download provenance. The local weight file size is 346,293,852 bytes in recorded metadata. Obtain other unpublished checkpoints and split metadata from the authors or their authorized archive; no public download is invented. The frozen manifest supplies all 140 selected predictor checkpoint identities.

G6 is trained from fresh initialization and reuses G5 layer code, not a G5 checkpoint. G8 initializes from G6 epoch 30, trains on **9,656** real inner-train examples, and the recorded G8 memory run completed 40 epochs with best flow epoch 32. Its selected production bank has 13,793 rows but only 9,656 unique training conditions (4,137 repeats). The frozen G8 training and production metadata, feature-reference descriptor, normalization, geometry, and exact G6/G8 source snapshots are selected. The feature reference tensors, selected 500-case validation bank and any checkpoints remain external.

## Real portability limits

The research scripts derive project roots from their own locations, but frozen configuration and split certificates embed the absolute archive path `D:/SHARIF/PROJECT/EEGEYENET DATA/Position_task_with_dots_synchronised_min.npz`. Some historic restore logic also references `F:/sharif/project/eeg-gaze-conditioned-diffusion/`. These are provenance and execution assumptions, not portable defaults. Changing a config path changes its hash and can invalidate the original contracts; silently rewriting files or hashes is unacceptable.

`c_39_build_g8_bank.py` verifies more than G8 weights: it checks G6 and G8 training snapshots, predecessor manifests, the original G6 production conditions, G8's completed 500-case development panel, the reviewed signal comparison and their hashes. Merely supplying the two checkpoints does not make its preflight pass. Some original preflight/check commands also create locks or metadata; they were not executed here.

A safe separate packaging helper can inventory external files, accept explicit candidate paths, and compare checksums without loading data/weights or editing any frozen source. Original research entry points require an isolated author-compatible layout with the exact archived metadata, or a newly documented and independently validated relocation layer. Neither is implied by the lightweight manuscript build. Run any future research in a separate workspace: original commands write/resume queues and must not target preserved evidence.

The original full-bank audit handles both G8 and Zuna. Its large matched-reference manifest contains row-level inputs and remains external; the compact saved summary and derived paper summary are selected. Do not advertise rerunning that unchanged entry point as a G8-only command, and do not represent its training-reference comparison as held-out fidelity or privacy evidence.

## Verification boundaries

The NumPy Unicode compatibility entry point preserves `weights_only=True`, mmap, checkpoint hash validation and a narrow temporary allowlist for NumPy scalar/dtype constructors. Preserve both the original frozen evaluator and this additive compatibility module. Do not replace it with unrestricted pickle loading.

This audit verifies file selection and current source hashes. It does **not** certify a complete end-to-end research replay. Missing external data, row-level metadata, generator and predictor checkpoints, production banks, development-panel arrays and exact filesystem bindings remain documented prerequisites. Manuscript rebuilding from the released summaries is independently testable without them.

## Final independent package readback

All **413 selected copies** are present and match both the audit SHA256 values and the original workspace bytes. The original selected sources remained unchanged during packaging. The **155-file executable import closure** has **737 resolved local import edges**; no missing local import target was found. Both Pyramidal dynamic loader targets are present. All **17 frozen evaluator source/configuration hashes** match. G6/G8 training source snapshots and the MNE geometry, origin and license are present with original bytes.

The parent intentionally omits broad archive-transfer manifests and historical prepared metadata from the paper payload; their recorded hashes remain external prerequisites for unchanged full-research checks. This does not affect rebuilding the manuscript or reaggregating its saved test metrics. The original readback covered revision 3. After revision 4 completed its delivery and verification, the parent selected revision 4 and retained revision 3 in local Git history; the additional closure audit below supersedes the earlier manuscript selection. This readback is static and byte-level; it does not certify research execution.

## Verified revision 4 build closure

The revision-4 gate previously selected verified revision 4; it is superseded by the revision-5 gate below. All **40 v4 source-map entries** match the source workspace and package bytes, and every required build file has an original-path/SHA256 mapping. The **413 research dependency files** were rechecked and remain unchanged. V4 delivery, verification and clean-source-rebuild evidence all record successful checks.

`make_figures.py` invokes the simplified `make_architecture.py` using `runpy`. The detailed alternative has its own `make_architecture_detailed.py`; the separate packaging build helper now invokes it after the main figure builder, preserving both regenerated alternatives when it clears the delivered figure outputs. Both helpers need only NumPy, Matplotlib and the standard library, with Arial specified for rendering. They generate seeded schematic waves and do not load EEG or checkpoints. Their PDF/SVG/PNG outputs and geometry-review metadata are packaged. Main LaTeX uses the simplified `architecture.pdf`.

Revision 4 preserves byte-identical Word output, bibliography, first-page content, aggregate JSON, main table and numerical values, data-efficiency PDF, table/Word builders and `make_figures.py`. The main-text diff changes the figure caption and the bibliography balancing trigger (`4` to `6`). No new research result or numerical input is introduced.

## Verified revision 5 build closure

The earlier private-package gate selected verified revision 5. At that gate, all **38 v5 source-map entries** matched both the original workspace and package bytes, with all required build files and diagram alternatives mapped. The public-template exclusion and subsequent bibliography refresh are recorded below. All **413 research dependency files** remain unchanged. The new compact architecture changes drawing labels, mathematical notation and geometry metadata; its import closure remains NumPy, Matplotlib and the standard library. No additional third-party Python package is needed.

The detailed architecture helper, main figure dispatcher, table/Word builders, numerical aggregates, table outputs, first-page content, Word document, bibliography and data-efficiency PDF are byte-identical to v4. The main-text change is confined to the Figure 1 caption. Both architecture generators remain schematic drawing tools and access no EEG, checkpoint or research service.

## GitHub saved-metadata CI review

The concrete `.github/workflows/verify.yml` uses Python 3.12 on Ubuntu and Windows, SHA-pinned checkout/setup actions, read-only repository permission and checkout credential persistence disabled. It runs package verification, numerical-evidence verification, the CSV/README export checker in `--check` mode, and `git diff --exit-code`. There is no research command, installation of a GPU environment, secret requirement or source-path override. The static dependency review found no blocking platform issue.

`verify_package.py`, `verify_numbers.py` and `export_results.py` use the standard library only; the export helper imports the adjacent numerical audit module. The numeric audit and export check both passed locally with `python -B -S`, explicitly disabling site-packages. They reported zero new test evaluations, model inferences and EEG reads. The committed `* -text` Git attribute is essential to preserve frozen byte hashes across both runners. Exported files use deterministic UTF-8/LF bytes, and CI verifies rather than regenerates them.

This lightweight CI does not build the PDF or Word companion, so its portability does not establish that Arial/Times New Roman, TeX or Microsoft Word are available on hosted runners. Full document and research reproduction retain their separately documented dependencies. The parent must reseal the final inventory after all edits and validate the fresh clone. Actual GitHub execution and upstream resolution of the pinned action commits were not performed by this independent dependency audit; the workflow's configuration is what was checked here. The parent's clean v5 paper-build report records all six document checks passing.


## Public export dependency gate

The public export removes the standalone conference Word template. At removal, the manuscript selection decreases from 38 to **37 exact original copies**. The subsequently added reference-17 verification restores the public manuscript selection to **38 files**, with the standalone template still absent. The unchanged original `make_first_page.py` remains included. Default CPU PDF reconstruction never needs this template. The separate build helper accepts `--word --word-template PATH`, validates the historical Transitional SHA256 `cdbc9750e1fcdcc490055e04751a00123b04702ab35803efdc7055cd83a0fcd7` before creating output, and stages the input only inside the disposable build directory. Its two inputs remain `template/english_a4_transitional.docx` and `build/first_page_content.json`. See [Word input provenance and acquisition](../docs/WORD_TEMPLATE.md).

The official download is Strict OOXML with a different hash and size. Renaming it is not a conversion. A new Microsoft Word conversion is not promised to reproduce the historical ZIP bytes, so exact companion reconstruction requires the authorized archived Transitional file. The build helper neither downloads an input nor weakens the hash requirement. Three negative preflight checks ran with Python site-packages disabled: no template, template argument without `--word`, and the official Strict file. Each stopped with specific guidance before creating any output or importing document dependencies. Original builder bytes are unchanged.

All **413 selected research originals and package copies** were rehashed during this public-export audit: zero mismatches. The source workspace contains versions 1 through 5; no verified version 6 or later was found. V5 still states a blanket learning rate of 1e-4 and at most 500 epochs; the preserved reports distinguish five head epochs at 1e-4 from full-stage training at 1e-5 and its separate cap. That discrepancy remains explicit; this audit did not edit the manuscript or any research source.

During readback, a concurrent verified V5 bibliography correction was detected: reference 17 now labels article number 96 and prints the issue and DOI. `main.tex`, numerical inputs and research code did not change. The updated manuscript PDF SHA256 is `6c906963708558735929096ab8e97953b22863f1317ae61b110bea93f32da2a9`, and `references.bib` is `cd970c24cf32f1b8d49659457905f4f89ed1045356aaf1e1669c0d42cefe7b98`. The parent adopted the refreshed delivery/verification evidence, original copies and source mapping, plus `review/reference17_check.json`. Final independent readback checked all **38 current public manuscript copies** against their source mappings and original workspace: zero mismatches, no standalone template, and the Word builder unchanged. Earlier 38-file and bibliography-identity statements describe the private snapshot checked at that time.

## Bank conditioning preflight boundary

Static tracing follows G8 production preflight to G6 `_load_conditions` and `c_synthetic_g5_banks.validate_conditions`. It reconstructs the seeded TRAIN-only order and checks row numbers, train positions, source indices, subject IDs and indices, stimulus strata and occurrence counters. There are 13,793 conditions drawn from 9,656 unique inner-training rows, with 4,137 repeats and 20 training identities. Float64 pixel coordinates and float32 normalized coordinates must be finite, shape `(13793, 2)`, and match the saved one-time normalization exactly. The production noise seed is 20261117; the condition-order seed is 20261118.

The validator binds the exact condition archive SHA256 and prior split, normalization, G6/G8 snapshot and checkpoint evidence. It does not reread raw-archive pixel coordinates: that provenance comes from the frozen condition bytes and original `read_training_conditions`, which selected verified TRAIN labels when the condition archive was created. The original G8 preflight deserializes a checkpoint and reads condition arrays, so it was not run for this packaging audit. A separate saved-metadata verifier can validate recorded claims without pretending to revalidate omitted arrays or produce a new bank.

## Pre-release history scan

A read-only scan covered all **823 reachable private-history blobs**, including **787 text blobs**, and all **793 current tracked paths**. The largest blob was **1,974,990 bytes**. No raw-array/checkpoint suffix, credential/cache filename, common private-key/token signature or blob at least 5 MiB was found. Secret-pattern scanning is bounded evidence, not a guarantee that arbitrary sensitive content is absent; no secret values were emitted.

The standalone 35,285-byte template blob remained reachable in the private history even after removal from the current tree. The parent preserves that private pre-release archive and prepares a fresh public root without the blob. The final public reachable-history scan and package reseal are release gates owned by the parent; deleting only the current file would not satisfy the history requirement. The public CI's saved-bank checker was subsequently reviewed and passed under Python -B -S: standard-library only, no writes/network/research calls, with explicit saved-metadata scope. The final expanded evidence counts are emitted by the helper. No model, EEG, checkpoint, research environment or original research file was changed by this audit.
