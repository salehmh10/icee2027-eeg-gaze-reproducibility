# Independent documentation and license audit

Audit date: 2026-12-09. Role: documentation, provenance attribution, rights and metadata review. This audit reads saved sources and primary-source rights statements; it runs no training, EEG generation or held-out evaluation. Final package-wide content checks are separate from the original-source checks recorded below.

## Authoritative manuscript

The final selected manuscript is `paper/icee2027_manuscript_v5`. Revisions 4 and then 5 became successfully verified during package preparation and superseded the initially selected v3, as required by the latest-verified-delivery rule. The v5 `DELIVERY_MANIFEST.json` and `VERIFICATION.json` record five A4 pages, successful checks, visual review of all five PDF pages and the one-page Word companion, and a clean source rebuild. Prior package revisions are preserved in local Git history. This is verification of a manuscript version, not evidence of conference acceptance.

`main.tex` SHA256 independently recomputed: `913128c68841e238f00226a35ad74f3be685c06219fbda67de3abe9693e2e2d7`.

| Field | Verified manuscript value |
| --- | --- |
| Title | Gaze-Conditioned EEG Synthesis for Data-Efficient Gaze Regression |
| First/corresponding author | Saleh Mohammadhasani |
| Email | saleh.hasani83@sharif.edu |
| Second author | Mohammad Bagher Shamsollahi |
| Email | mbshams@sharif.edu |
| Affiliation | Department of Electrical Engineering, Sharif University of Technology |
| Location | Tehran, Iran |

No ORCID, manuscript DOI, acceptance status or public repository URL should be invented. The verified source already acknowledges Codex assistance and states author responsibility. Its prospective release statement must not be restated as an accomplished release.

## Required scientific qualifications

The English and Persian package guides must preserve these statements, with the final manuscript as authority:

- There are 132 main evaluations (11 conditions × 4 regressors × 3 seeds) and 8 supplemental seed-11 evaluations; seed SD is descriptive sample SD (`ddof=1`), not a confidence interval or significance test.
- Earlier A/B development used this same test partition. Freezing the C roster does not make it a never-observed test set.
- Split disjointness is established for retained identifiers, recording components and exact retained time vectors. Metadata do not independently establish a complete mapping to biological individuals; 48 identifier-by-seed pairs are not 48 independent participants.
- The generator saw 9,656 inner-training real windows. Predictor 10%/20% budgets are not equivalent whole-pipeline data-acquisition savings.
- A single generator checkpoint (G8 epoch 32), a single synthetic bank and one retained partition underpin the results. G8 depends on the pre-existing G6 epoch-30 initialization.
- The 10%/20% real-only arms schedule 22/44 updates per epoch; mixtures and synthetic-only arms schedule 216. AMP may skip updates and training epoch totals also differ, so update budgets confound interpretation.
- Pyramidal uses LAST weights and other regressors use BEST weights under the frozen protocol.
- No controlled memory/spectral/identity ablation or G8 within-identity gaze-label shuffle was completed. Developmental G6/G8 comparisons do not isolate memory effects; coordinate-intervention, simple-augmentation and conditional-VAE controls are future work.
- Weighted generator-training signal comparisons are not held-out fidelity evaluations or privacy demonstrations. Reduced RMS-feature variability remains a reported limitation.
- Minimally preprocessed EEG retains ocular components. The study does not isolate neural activity from eye-movement-related potentials.

Reconstructing saved tables/figures/PDF can be CPU-only and does not establish training reproducibility. Word rendering has an additional Microsoft Word/Windows dependency in the historical workflow; `python-docx` creation alone does not verify layout. Preserve `make_architecture.py`, `make_architecture_detailed.py` and their vector exports for the compact v5 Figure 1 and its detailed alternative.

## Rights findings and required files

| Material | Evidence | Disposition |
| --- | --- | --- |
| Authors' code/documentation | Original tree had no root license; user subsequently explicitly selected MIT | Root LICENSE records copyright 2026 Saleh Mohammadhasani and Mohammad Bagher Shamsollahi; third-party and content exclusions remain |
| EEGEyeNet code | Local MIT LICENSE, copyright 2021 Ard Kastrati; full notice in `paper_cnns.py` | Retain `provenance/reference_sources/neural_baselines_research/eegeyenet_d4d7209/LICENSE` |
| MNE geometry | Local `origin.json`, full BSD 3-Clause `MNE_LICENSE.txt`; upstream v1.12.1 license agrees | Retain `.sfp`, origin record and license together |
| IEEEtran | Unchanged local `.cls` and `.bst` headers state LPPL 1.3 | Retain notices and link the complete upstream work |
| Word template | `paper/.../provenance/template_sources.json` identifies official ICEE source | Preserve source/conversion provenance; standalone template excluded from public export and acquired externally |
| Google ViT weights | Immutable-revision local manifest says Apache-2.0; model card agrees | Exclude weight bytes; retain pinned URLs and hashes |
| EEGViT reference code | No local license; inspected public root lists no LICENSE | Do not copy the unlicensed reference Python snapshot by default; retain citation and source manifest |
| TF/Zuna reference trees | TF Apache headers; Zuna nested source has additional licenses | Exclude unnecessary reference trees from paper scope |

Primary-source links and attribution appear in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). Rights statements were checked using the dataset paper, Google model card, MNE upstream license, CTAN and Creative Commons; official OSF and ICEE pages were not retrievable through the web tool, so current portal conditions were not independently certified. No downloads of EEG or weights were performed.

Dataset license evidence is stronger than merely inferring rights from code: [EEGEyeNet's Author statement and Appendix F.6](https://arxiv.org/html/2111.05100v2) explicitly identify CC BY 4.0 for public data, while Appendix I discusses scientific-purpose access and private medical information. The study's partition is a modified research derivative and must be credited as such. The package intentionally keeps its nine A0 row-level proofs, generator assignments and conditions outside Git, documenting hashes and acquisition routes instead. No claim is made that all future uses or synthetic-data disclosures are privacy-safe.

## Metadata export inspection

An independent standard-library JSON scan examined exactly 142 authoritative frozen-evidence files: `summary.json`, `frozen_manifest.json` and all 140 `runs/*/record.json`. Forty-nine files contained local Windows paths in `archive_path` or `archive_root`. No email addresses or credential-like JSON key names were found in this subset. The identifiers present were EP88, EP93, EP94 and EP97. The records contain aggregate/per-identifier metrics and hashes; this scan does not certify that every other possible export is free of sensitive metadata.

Other inspected provenance includes absolute local paths in the A0 split manifest, pretrained-weight manifest and MNE origin record. These are reproducibility provenance with portability and publication-review implications. Preserve them in the local source-faithful package. A public sanitized view, if produced, must be a separate derivative with explicit transformation and original/new hashes.

Read-only inspection of the three DOCX ZIP containers found no comment parts. `ICEE2027_First_Page.docx` and `template/english_a4_transitional.docx` contain `lastModifiedBy` = `saleh mh`; the original IEEE/ICEE template contains `lastModifiedBy` = `Young, Sherri`. The final document's creator matches the two manuscript authors. These properties remain unchanged to preserve file hashes; their presence is disclosed before public-release review.

## Audit outcome

The source manuscript supports the stated author metadata and scientific limitations. Third-party attributions can be preserved without modifying original research sources. Explicit MIT approval resolves the code/documentation license decision. The user subsequently authorized public sharing of their manuscript and saved results. Copyright can remain retained without inventing another content license. The reviewed public export excludes the standalone Word template and preserves the reviewed source-faithful metadata; those matters do not require another approval gate. The independent numerical audit also found that the manuscript's blanket 1e-4 learning-rate/500-epoch wording omits the transfer regime: five head epochs at 1e-4, full tuning at 1e-5, up to 500 full epochs for synthetic transfer, and matched continuation budgets. The wording discrepancy is an explicit erratum alongside the authorized public export, not an additional release-approval requirement. The source-faithful v5 package does not conceal or silently correct it; a later correction would be a new manuscript revision. These documented qualifications do not prevent delivery and validation of the authorized public export. No full research reproduction, anonymity certification or acceptance claim is supported by this audit.
## Final documentation review

Independently reviewed the finished `README.md`, `README_FA.md`, `CITATION.cff`, and all six guides: `BUILD_PAPER.md`, `CLAIMS_AND_EVIDENCE.md`, `DATA_AND_WEIGHTS.md`, `ENVIRONMENT.md`, `REPRODUCE_RESEARCH.md` and `RELEASE_CHECKLIST.md`. Compared their claims with `NUMERICAL_AUDIT.md`, `DEPENDENCIES.md`, the original verified manuscript, and `build_verification.json`. The first review used v3; the source reviews below verify adoption of v4 and subsequently v5. Later explicit private-GitHub/MIT authorization, followed by conditional public-sharing authorization, supersedes the earlier local-only/unselected-code-license status. The final public-export review is recorded below.

- Author names, email addresses and affiliation agree with the approved manuscript. Citation metadata uses an unpublished preferred citation and no invented DOI, ORCID, repository URL or acceptance/publication date.
- Both guides separate CPU manuscript reconstruction from an unverified research rerun. Original research commands are described as future execution in a separate workspace; preflight side effects and path/hash limitations are disclosed.
- The data guide correctly names all nine external A0 proofs, exact archive and split identities, external G6 epoch-30/G8 epoch-32 weights, unique/repeated bank conditions and image-pretrained weight hashes. Missing unpublished artifacts are acquired from the authors or an authorized archive, without fabricated public links.
- The environment guide separates observed lightweight build versions from recorded CUDA dependencies and does not claim a fresh package-index resolution was tested. Its Word caveat is consistent with the delivered document and the OOXML comparison.
- Result authority, main/supplemental counts, descriptive seed SD and all major scientific qualifications are retained. The transfer-learning wording discrepancy is visible in the README and release checklist, with no unauthorized alteration of the approved manuscript.
- The release checklist documents the author-license status, Word-template rights, metadata export and scientific wording correction; the later MIT selection resolves the code/documentation decision only. It must distinguish the authorized public export and documented erratum from an unverified full research replay.

A broader metadata scan of the then-current payload parsed 395 JSON files successfully, excluding `.build` and `.git`. Seventy-five JSON files contained local absolute paths; email strings were limited to the two manuscript contacts. The one credential-key candidate was `authorization` in `configs/research_final_test_v2.json`; inspection showed a historical experiment-authorization statement, not a credential. That statement is preserved provenance, not present authorization to rerun a test. No raw arrays or model tensors were read by this review. This scoped automated scan and manual review are not a guarantee that every possible sensitive detail has been anonymized.

## Historical verified v4 adoption

Read v4 delivery and verification records after they completed. Recomputed SHA256 for its `main.tex` and compared v4 against v3 without changing either source. The only textual LaTeX changes are Figure 1's simplified-overview caption and the bibliography column-break trigger (`4` to `6`). Author metadata, results and scientific limitations are unchanged; the learning-rate/epoch-cap wording issue therefore remains applicable.

The following v4 files are byte-identical to v3: `references.bib`, `ICEE2027_First_Page.docx`, `IEEEtran.cls`, `IEEEtran.bst`, `template/english_a4_transitional.docx`, `provenance/template_sources.json`, `tables/test_aggregates.json`, and `tables/main_results.tex`. Their unchanged bytes preserve the license, Word-property and result findings above. The v4 Word SHA256 remains `c9a68d0f8c8ff6473bfd42a0ebd82336c9e5e023601cd3fadc5f0380c0e956e5`; the delivered PDF is `f29ff7e2006e26f3b8a3a6e47f7d6a2bcbc6d42e89fa1ba83ffae6e42166bc46`. Notices pointed to v4 at that stage; the final selection is now v5. V4 was supplied by the concurrent manuscript workflow; this packaging audit did not revise research or manuscript content.

## Historical verified v5 and authorized MIT/private-GitHub update

Read v5 delivery and verification records and independently compared its source to v4. The only `main.tex` difference is the Figure 1 caption; author metadata, result values, scientific limitations and the rate/epoch wording issue remain unchanged. Recomputed v5 `main.tex` SHA256 is `913128c68841e238f00226a35ad74f3be685c06219fbda67de3abe9693e2e2d7`; delivered PDF SHA256 is `098e8163b720c72099c91ed642f3328ca784ed6213a2d7688af1b0e46de6fa9e`.

The v5 bibliography, final Word first page, IEEE class/style, converted Word template, template provenance, test aggregates, main result table and data-efficiency PDF are byte-identical to v4. The Word SHA256 remains `c9a68d0f8c8ff6473bfd42a0ebd82336c9e5e023601cd3fadc5f0380c0e956e5`. Thus the existing third-party and document-property findings still apply. Notices now reference v5. No copied source, license, manuscript or experiment metadata bytes were modified by this audit.

The user subsequently explicitly requested a private GitHub repository named `icee2027-eeg-gaze-reproducibility` and selected MIT. Added a standard MIT LICENSE for the authors' original code and package documentation, with copyright (c) 2026 Saleh Mohammadhasani and Mohammad Bagher Shamsollahi. LICENSE_STATUS defines scope and excludes third-party material, manuscript content, dataset-derived material, saved result metadata and pretrained weights from any new MIT grant. This resolves the prior code-license choice without implying public Word-template redistribution rights or changing dataset terms. The authorization permits the requested private repository; it is not a public-release or conference-acceptance claim. Actual remote creation, visibility and uploaded commit verification are the release coordinator's separate checks.

## Bounded public-export review and later sharing authorization

The user subsequently authorized public sharing of their own manuscript and saved results once the requested bank conditions were confirmed. Bank verification is handled by the separate evidence audit. This rights review adds no new permission gate for the already authorized scope. MIT continues to cover original code and package documentation; the manuscript and saved result content can be publicly shared with copyright retained and without an invented additional license. The protocol wording discrepancy remains prominently disclosed as an erratum.

Read-only audit of **all locally reachable Git history** at commit `13dd9d9` inspected seven commits, 823 distinct file blobs, 863 paths and 75,246,545 bytes. The only refs were local `main` and `origin/main`; there were no local tags. This does not purport to inspect GitHub-only caches or hidden provider refs. Every reachable blob was checked for GitHub token, AWS access-key and private-key patterns; none matched. There were no EEG/condition/split array files, checkpoints or additional ZIP containers. The two DOCX blobs were inspected as ZIP/XML containers:

| Blob and bytes | All historical locations | Public-export disposition |
| --- | --- | --- |
| `13bf272e6b77aaf6c1b74d4da8840a523491a708`, 21,447 bytes | `paper/icee2027_manuscript_v{3,4,5}/ICEE2027_First_Page.docx` | Retain the authors' exact delivered manuscript companion |
| `c7e9606184291b17043778800bfb463e41e91354`, 35,285 bytes | `paper/icee2027_manuscript_v{3,4,5}/template/english_a4_transitional.docx` | Exclude the standalone IEEE instructional template from public history |

Both documents have no comments, embedded objects or images. The first-page document contains 658 words of manuscript content; the template contains 2,562 words. A read-only word-sequence comparison found no shared contiguous instruction sequence of eight or more words. [IEEE conference-template guidance](https://cai.ieee.org/2025/manuscript-templates-for-conference-proceedings/) explains template use for preparing papers and removal of instructional text. This supports distinguishing the authors' manuscript output from redistribution of the standalone template; it does not establish a general template redistribution license. Current official ICEE and central IEEE template pages were not retrievable through the web tool, so no new permission was inferred from unavailable pages or the absence of a license.

Historical absolute paths appeared in 121 text-file paths. They identify local research/archive locations; the inspected published EP identifiers and editor properties do not provide private biological identities or credentials. These reviewed fields remain unchanged. All seven historical commits use the author's personal Git email; a fresh public root can use a verified GitHub noreply address while the original commit identities remain in the private archive. This is a limited export assessment, not a certification that arbitrary EEG or synthetic data are anonymous.

The smallest rights-focused change is removing the **one standalone-template blob** from the public history and moving its acquisition/hash information to the external-input catalog. The author-owned PDF, DOCX, figures, evidence, hashes and source code remain intact. No bulk redaction or research-source modification is warranted by this audit.

A fresh public Git history is prepared from the reviewed v5 payload; the complete prior history is designated for a separate private repository named `icee2027-eeg-gaze-reproducibility-private-archive` plus a local bundle. The clean public destination retains `icee2027-eeg-gaze-reproducibility`. This avoids exposing excluded historical content while preserving the original evidence chain privately. Simply deleting the current template would leave prior commits intact, and [GitHub documents](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository) that rewriting an existing remote can leave SHA-addressable cached views. This recommendation does not assert that the archive/public repository operations are already complete; their actual identity, visibility and commit state are verified by the release coordinator.
