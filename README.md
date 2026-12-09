# Gaze-Conditioned EEG Synthesis for Data-Efficient Gaze Regression

**Saleh Mohammadhasani and Mohammad Bagher Shamsollahi**  
Department of Electrical Engineering, Sharif University of Technology, Tehran, Iran  
Manuscript prepared for **ICEE 2027 · verified revision 5**

[Paper (PDF)](paper/icee2027_manuscript_v5/ICEE2027_Manuscript.pdf) · [Saved results](results/README.md) · [Code guide](docs/CODE_GUIDE.md) · [Build the paper](docs/BUILD_PAPER.md) · [فارسی](README_FA.md)

This repository accompanies the paper on gaze-conditioned EEG generation and downstream gaze regression. It contains the verified manuscript, original research code and configurations, saved experiment summaries, and tools that reconstruct the paper without EEG data or a GPU.

This is the **public code and saved-evidence repository**. All reported experimental results come from completed, frozen runs; no training, EEG synthesis or held-out evaluation was performed while preparing this package. Full research reproduction remains dependent on external data, weights and the original execution environment.

![Gaze-conditioned EEG generation with axial attention, spectral conditioning and latent memory](paper/icee2027_manuscript_v5/figures/architecture.png)

*Figure 1 from the approved manuscript. Waveforms are schematic. [Vector PDF](paper/icee2027_manuscript_v5/figures/architecture.pdf) · [Editable SVG](paper/icee2027_manuscript_v5/figures/architecture.svg)*

## Read the work

| Start here | Contents |
| --- | --- |
| [Manuscript](paper/icee2027_manuscript_v5/ICEE2027_Manuscript.pdf) | Five-page verified paper; [TeX](paper/icee2027_manuscript_v5/main.tex), [references](paper/icee2027_manuscript_v5/references.bib), [Word first page](paper/icee2027_manuscript_v5/ICEE2027_First_Page.docx) |
| [Results and evidence](results/README.md) | Readable result table, downloadable CSV, original run records and hashes |
| [Code guide](docs/CODE_GUIDE.md) | G8 generator, four regressors, experiment entry points and configuration map |
| [Paper reconstruction](docs/BUILD_PAPER.md) | Regenerate tables, figures and PDF from saved results on CPU |
| [Research reproduction](docs/REPRODUCE_RESEARCH.md) | Original execution map, missing inputs and filesystem constraints |
| [Data and weights](docs/DATA_AND_WEIGHTS.md) | Authorized acquisition routes and checksums for excluded inputs |
| [Environment](docs/ENVIRONMENT.md) | Lightweight paper dependencies versus recorded CUDA research environment |
| [Claims and audit](docs/CLAIMS_AND_EVIDENCE.md) | Scientific boundaries, evidence mapping and independent reviews |

## Saved main results

Table I, panel B: test **coordinate RMSE in mm**, mean ± sample SD over predictor seeds 11/22/33, on all 2,779 held-out windows. Lower is better. Mixtures fill the remaining predictor-training budget with synthetic samples.

| Regressor | 10% real | 10% real + synthetic | 20% real | 20% real + synthetic |
| --- | ---: | ---: | ---: | ---: |
| Pyramidal CNN | 103.84 ± 7.53 | 70.63 ± 0.84 | 74.05 ± 7.77 | 70.10 ± 0.11 |
| SF-Raw | 67.27 ± 3.89 | 63.62 ± 3.25 | 64.92 ± 2.79 | 63.17 ± 2.52 |
| TCNet without TCN | 66.02 ± 1.22 | 60.41 ± 0.42 | 62.08 ± 0.61 | 59.95 ± 0.87 |
| Population readout | 71.63 ± 1.74 | 62.29 ± 0.19 | 67.05 ± 1.07 | 61.53 ± 0.10 |

[Full Table I CSV](results/main_results.csv) includes full-real, synthetic-only and both continuation controls. [Original table values](paper/icee2027_manuscript_v5/tables/main_results_values.json) and [cell-to-record evidence](provenance/table_evidence.json) retain the unrounded values and source hashes. These percentages describe predictor training: generator training already used **9,656 real inner-training windows**.

The result authority is the [frozen summary](artifacts/c_icee_frozen_test_v1/summary.json) and its **140 completed records**: 132 main evaluations (44 three-seed groups) and 8 supplemental single-seed evaluations. The supplements are not three-seed results. See the [complete experiment inventory](provenance/experiment_inventory.csv).

## Use this repository

Clone the public repository:

```sh
git clone https://github.com/salehmh10/icee2027-eeg-gaze-reproducibility.git
cd icee2027-eeg-gaze-reproducibility
python tools/verify_package.py
python tools/verify_numbers.py
python tools/export_results.py --check
python tools/verify_bank_conditions.py
```

The four checks use **Python 3.12+ and the standard library only**. They verify saved evidence, copied source hashes and exported results. They do not import research models or load EEG/checkpoints. [GitHub Actions](.github/workflows/verify.yml) runs these checks on Linux and Windows.

To reconstruct the paper, prepare the [document environment](docs/ENVIRONMENT.md), including TeX and the required fonts, then run:

```sh
python tools/build_paper.py --output .build/my-paper
```

Use a new output directory. This builds the figures, table and PDF without changing the packaged delivery. Optional Word regeneration requires an externally acquired template; see [Word instructions](docs/WORD_TEMPLATE.md). The [build guide](docs/BUILD_PAPER.md) documents prerequisites and the verified boundary. The [research rerun guide](docs/REPRODUCE_RESEARCH.md) is a separate workflow requiring external data, G6/G8 checkpoints, image weights and CUDA; it has not been validated end to end.

## Bank conditions and availability

The [bank-condition audit](audit/BANK_CONDITIONS_AUDIT.md) verifies **13,793 rows from 9,656 unique training windows, with 4,137 repeated rows**. Conditioning source indices match the exact generator-training partition, with no intersection with held-out validation/test indices. The G6 and G8 condition files have identical recorded SHA256. The local G8 EEG bank was independently streamed and its SHA256 matched the production record; it contains `13,793 × 128 × 500` float32 samples.

The **bank, row-level conditions and weights are not distributed in this Git repository**. [Acquisition instructions and exact hashes](docs/DATA_AND_WEIGHTS.md) distinguish locally verified files from missing checkpoints/development inputs. CI checks saved metadata and audit-source hashes; it cannot rehash external arrays that are not in the checkout. No generation or new test evaluation was run for this audit.

## Files and provenance

| Location | Contents |
| --- | --- |
| [paper/](paper/icee2027_manuscript_v5) | Approved manuscript v5, figures, tables and document builders |
| [src/eeg_gaze/](src/eeg_gaze), [scripts/](scripts), [configs/](configs) | Unmodified research implementation, required import closure and settings |
| [results/](results) | Derived, checked CSV presentation of saved manuscript results |
| [artifacts/](artifacts), [reports/](reports) | Selected original summaries, training reports and evaluation records |
| [provenance/](provenance) | Source SHA256 map, external-input catalog, licenses and evidence inventory |
| [tools/](tools) | Separate packaging, verification and CPU document-build helpers |
| [docs/](docs), [audit/](audit) | Reader guides and independent dependency, numeric and license reviews |

[source_files.json](provenance/source_files.json) records original relative paths and SHA256 for exact source copies. [FILE_MANIFEST.json](provenance/FILE_MANIFEST.json), checked by [MANIFEST.sha256](MANIFEST.sha256), covers the package payload. Earlier manuscript selections and full pre-release history remain in a private archive; the public Git history starts with the reviewed v5 export. Historical helper modules appear only where imports or frozen provenance require them; their inclusion does not extend the paper's claims.

Raw EEG/gaze arrays, row-level split proofs, synthetic banks, model/optimizer tensors, virtual environments and the reference-PDF library are excluded. Original metadata still includes historical local paths and selected pseudonymous identifiers. These retained provenance fields were reviewed for public distribution; no claim of complete anonymization is made.

## Interpretation and limitations

The held-out partition had already been used in earlier stages A/B. The study uses one G8 checkpoint/bank and one split; four retained identifiers do not prove complete biological identity or establish independent participant-level inference. Update budgets and epochs differ. Signal comparisons use a weighted training reference and do not establish held-out fidelity or privacy. No completed architectural ablation or G8 within-identity gaze-shuffle causal control is claimed.

The independent audit found **one clarification to the preserved v5 manuscript**: transfer uses five head epochs at `1e-4`, then full fine-tuning at `1e-5`; synthetic transfer permits up to 500 full epochs plus the five head epochs, while real continuation uses matched full budgets. Approved manuscript bytes are preserved; the [protocol clarification](docs/PROTOCOL_CLARIFICATION.md) states the executed settings explicitly. All tabulated values pass the saved-record audit. See [numerical review](audit/NUMERICAL_AUDIT.md) and [validation](audit/VALIDATION.md).

## Citation, license and maintenance

Use [CITATION.cff](CITATION.cff) to cite the accompanying unpublished manuscript. No acceptance, DOI or publication date is asserted. Author-owned code and package documentation are available under the [MIT License](LICENSE); [scope and exclusions](LICENSE_STATUS.md) distinguish manuscript/data-derived content and third-party materials. Retained third-party terms are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), and the [public-release review](docs/RELEASE_CHECKLIST.md). Correspondence: saleh.hasani83@sharif.edu; mbshams@sharif.edu.
