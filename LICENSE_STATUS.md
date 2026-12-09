# License and public-export status

The user selected the **MIT License** for the authors' original code and package documentation and subsequently authorized public sharing of their manuscript and saved results. This package is prepared for public distribution as `icee2027-eeg-gaze-reproducibility`. [LICENSE](LICENSE) records copyright (c) 2026 Saleh Mohammadhasani and Mohammad Bagher Shamsollahi. Public repository creation and visibility are verified separately; this notice does not claim conference submission, acceptance, a publication DOI or a newly issued content license.

## Scope of the MIT selection

MIT applies to the authors' original project code, configuration code, packaging tools and package documentation, including original reproduction guides and audits. Original copied research files and their historical hashes remain unchanged. Existing third-party notices in adapted source remain in force.

The root MIT license does not replace third-party terms or license material the authors do not own:

- EEGEyeNet reference code retains its existing MIT notice and Ard Kastrati copyright.
- MNE montage geometry retains BSD 3-Clause terms and its original notice.
- IEEEtran class/style retain LPPL 1.3 notices.
- The standalone ICEE Word template is **excluded from the public export**. Its official acquisition URL and original/conversion hashes remain as provenance; no open redistribution right is asserted.
- EEGEyeNet data and dataset-derived material retain applicable CC BY 4.0 attribution and terms. Original data, row-level split proofs and condition arrays are not relicensed as MIT.
- Image-pretrained weights retain upstream terms and are excluded from Git.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for source URLs, attribution and preserved licenses.

## Manuscript, results and metadata

The authors have authorized public distribution of their manuscript PDF, figures, source text, first-page DOCX and saved experimental results. Copyright in that author-owned content is retained; this package does not invent a separate Creative Commons or other content-license grant. The absence of such a grant does not block the expressly authorized public sharing. Third-party content and applicable dataset terms remain separate.

The final first-page DOCX contains the authors' manuscript content and is retained byte-for-byte. The standalone template containing IEEE instructional prose is external instead. Optional Word regeneration therefore requires the documented externally acquired template; the CPU figure/table/PDF build remains independent of it.

Reviewed historical drive paths, document editor properties and published pseudonymous identifiers are retained in original evidence to preserve provenance hashes. They are not credentials, and their presence does not create another approval gate after the authorized public-export review. Nine A0 split proofs, row-level generator assignments, gaze/identity condition arrays, raw EEG, full synthetic banks and checkpoints remain outside Git. Public availability of aggregate results does not imply that synthetic EEG is privacy-preserving.

## Provenance and scientific qualifications

The public export is prepared with fresh Git history. The complete pre-export history is designated for `icee2027-eeg-gaze-reproducibility-private-archive` and a local bundle, so removing the standalone template from public distribution does not erase the original audit history. Actual archive and public-remote operations are recorded by the release verification, separately from this notice.

The [numerical audit](audit/NUMERICAL_AUDIT.md) records an explicit erratum: the manuscript's blanket learning-rate/epoch-cap wording omits transfer-stage settings. The approved v5 manuscript remains unchanged and the discrepancy is disclosed alongside it; this is not an additional public-release approval requirement. Any later corrected manuscript must be a new identified revision with new hashes. Full research rerunning retains the separate prerequisites in the reproduction guide and is not certified by this package.
