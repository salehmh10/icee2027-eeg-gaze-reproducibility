# Public package validation

This export selects the verified v5 manuscript including its reference17 bibliography correction. It distributes code, manuscript assets and saved evidence; it does not claim complete research reproduction. No training, EEG generation, checkpoint loading, model inference or new held-out evaluation ran during preparation.

## Independent checks

| Review | Verified scope |
| --- | --- |
| [Dependencies](DEPENDENCIES.md) | Unchanged research import closure/source hashes; v5 build dependencies; public Word-template exclusion and read-only CI |
| [Numbers](NUMERICAL_AUDIT.md) | 140 records (132 main + 8 supplemental), 52 groups, 32 Table I cells, 10 Table II values, 36 Figure2 points and 292 evidence hashes |
| [Bank conditions](BANK_CONDITIONS_AUDIT.md) | Existing condition arrays, training-only membership, seeded allocation/repetition, normalization, checkpoint/panel identity and streamed production EEG SHA256 |
| [Documentation/licensing](DOCUMENTATION_LICENSE_AUDIT.md) | Authorship, rights notices, entire pre-release history scan and concrete public exclusions |

The root README and CSV use audited saved values. The approved manuscript's broad training-rate/epoch wording remains visible as a [protocol clarification](../docs/PROTOCOL_CLARIFICATION.md); its PDF and experimental results are not silently changed.

## Public document reconstruction

[build_verification.json](build_verification.json) records a fresh CPU build of all figures, the table and five-page PDF with no Word template. Extracted text matches every approved page; table bytes match; pages are A4; no undefined references or overfull boxes occur. All five rendered pages were reviewed, including the corrected bibliography page. Newly rendered PDF/figure metadata can vary, so byte-identical PDF reconstruction is not claimed.

A second build supplied the original authorized Transitional template explicitly with `--word-template` and regenerated the first-page DOCX. Every OOXML ZIP part is byte-identical to the approved Word delivery. Three negative preflights rejected a missing template, a template argument without `--word`, and the official Strict file before creating output. No fresh Microsoft Word pagination run was performed. The standalone template is absent from the public payload and every public Git commit; [acquisition instructions](../docs/WORD_TEMPLATE.md) remain.

## What CI checks

The four stdlib tools verify payload/source hashes and syntax/links, saved numerical evidence, CSV exports, and the recorded bank audit against packaged metadata. The bank verifier does not reopen external arrays or reproduce the local original-array audit; it explicitly reports that boundary and external hash-reference documents. It was independently reviewed and run with site-packages disabled. No research module is imported.

The artificial-coordinate metric smoke check uses only two invented coordinate pairs. The external-file helper streams only explicitly supplied files and never follows historic archive paths automatically. The external catalog includes the optional Word template and inherited row-level metadata excluded from public Git.

[clean_clone_verification.json](clean_clone_verification.json) identifies the exact clean-clone snapshot tested. [GitHub verification](GITHUB_VERIFICATION.json) records actual remote settings and CI results; later audit-only commits may differ from the payload-build commit. The public source/history scope and pre-release backup are recorded in [public_export.json](../provenance/public_export.json).

## Scope limits

The local production bank was byte-verified, but raw EEG, bank arrays, row-level conditions/splits, model weights, optimizer state and caches are not released in Git. Missing canonical G6/G8 weights, feature-reference tensors and development-panel arrays prevent a complete verified rerun. No new raw-signal privacy, biological-identity or causal claim is made. Historical paths and published pseudonymous labels were reviewed and retained as provenance.

Fresh package-index installation, complete path relocation, full external-input recovery and CUDA replay remain unverified. [Research reproduction](../docs/REPRODUCE_RESEARCH.md) documents those requirements separately from paper construction. MIT applies within the [stated scope](../LICENSE_STATUS.md), with existing third-party rights preserved.
