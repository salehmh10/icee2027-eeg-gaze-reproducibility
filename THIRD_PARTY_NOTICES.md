# Third-party notices

This research package preserves the licenses and provenance of incorporated third-party material. The authors' original code and package documentation use the explicitly selected [MIT License](LICENSE), subject to the scope and exclusions in [LICENSE_STATUS.md](LICENSE_STATUS.md). Third-party files, manuscript content, data and pretrained weights are not relicensed by that selection. The user has authorized public sharing of the authors' manuscript and results. This public export is prepared for `icee2027-eeg-gaze-reproducibility`; actual remote creation and visibility are verified separately. The audit date is 2026-12-09. Source snapshots and hashes are identified in the package manifests.

## EEGEyeNet reference code

`src/eeg_gaze/paper_cnns.py` ports the EEGEyeNet TensorFlow reference architectures, including the Pyramidal CNN used in this paper. Its original attribution and full MIT permission notice remain in the source. Reference: [ardkastrati/EEGEyeNet, commit d4d72097c6698a3a95d0a957025f43d86d5127c7](https://github.com/ardkastrati/EEGEyeNet/tree/d4d72097c6698a3a95d0a957025f43d86d5127c7), copyright (c) 2021 Ard Kastrati. The verbatim [MIT license](provenance/reference_sources/neural_baselines_research/eegeyenet_d4d7209/LICENSE) is included; SHA256 `a0f2c16074f429e655a970f9b46a7542a15e632476fd82edb9ef899cdd354613`.

The adaptation uses the study's 128 retained channels and PyTorch implementation, with documented TensorFlow-compatible behavior; `configs/part_a_cnn_models.json` records the differences and reference checks. The separate ARL `EEGModels.py` from the upstream repository is not part of this port. An MIT notice for EEGEyeNet code must not be applied to the dataset.

## EEGEyeNet dataset and derived metadata

Attribution: Ard Kastrati, Martyna Beata Płomecka, Damián Pascual, Lukas Wolf, Victor Gillioz, Roger Wattenhofer and Nicolas Langer, *EEGEyeNet: a Simultaneous Electroencephalography and Eye-tracking Dataset and Benchmark for Eye Movement Prediction* (2021). [Dataset collection](https://doi.org/10.17605/OSF.IO/KTV7M); [source paper](https://arxiv.org/html/2111.05100v2).

The source paper's Author statement declares the public data [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), separately from the code license. Attribution, a license link and notice of modifications are required. Its Appendix I also discusses scientific-purpose access and excludes personal/medical information. This package supports scientific reproduction and does not claim unrestricted privacy rights or certification of anonymity.

The packaged audit summaries and external-input catalog describe a **derived retained partition**, after source-identity/conflicting-label exclusions and overlap checks; it is not the original published benchmark split. The nine A0 row-level split proofs, generator split assignments and gaze/identity condition arrays are external prerequisites, with hashes and acquisition instructions, rather than redistributed files. If those derivatives are released later, retain the source attribution, CC BY 4.0 notice and description of changes. Pseudonymous identifiers in result summaries are not names and do not establish biological identity. Raw EEG, gaze arrays and full synthetic EEG banks are excluded from Git. Dataset access remains through the official collection; use the archive hash documented in the data guide, since another EEGEyeNet release is not an interchangeable input.

## MNE electrode geometry

`provenance/reference_sources/c_generator/GSN-HydroCel-128.sfp` is the MNE-Python nominal montage, recorded as copied from MNE-Python 1.12.1. SHA256: `edd0bd8e690ed4ff6bbdafd73342c69d1ad39096c1ed7f0c76bd6dd997d767a2`. Its [origin record](provenance/reference_sources/c_generator/origin.json) and [MNE license](provenance/reference_sources/c_generator/MNE_LICENSE.txt) are retained. Copyright 2011–2025 MNE-Python authors, BSD 3-Clause terms. [Upstream license](https://raw.githubusercontent.com/mne-tools/mne-python/v1.12.1/LICENSE.txt); [upstream geometry](https://github.com/mne-tools/mne-python/blob/v1.12.1/mne/channels/data/montages/GSN-HydroCel-128.sfp).

This is a nominal template, not participant-specific digitization or an independently verified match to the source archive's electrode XYZ coordinates. Copyright, redistribution conditions, disclaimer and non-endorsement requirement remain applicable.

## IEEEtran and the ICEE Word template

`paper/icee2027_manuscript_v5/IEEEtran.cls` (1.8b, 2015/08/26) and `IEEEtran.bst` (1.12, 2007/01/11) are included without byte changes. Their headers retain the contributor credits, copyright notices and LPPL version 1.3 terms. The class credits Gerry Murray, Silvano Balemi, Jon Dixon, Peter Nüchter, Juergen von Hagen and Michael Shell; the bibliography style credits Michael Shell and its acknowledged predecessors. [Official package and complete distribution](https://ctan.org/pkg/ieeetran); [LPPL information](https://www.latex-project.org/lppl/).

This package contains selected unchanged components, not the complete IEEEtran distribution; the link above provides the complete upstream work and documentation. The project authors support this research package; no IEEEtran author or IEEE endorsement/support is implied. Any later modification must preserve and satisfy the notices in the source headers.

The Word template originated from the [official ICEE A4 download](https://iceeconf.ir/Areas/Panel/Hamayesh/7/Files/a4_.docx), as recorded in [template_sources.json](paper/icee2027_manuscript_v5/provenance/template_sources.json). The historical working template `template/english_a4_transitional.docx` was a Microsoft Word conversion from Strict to Transitional OOXML. The **standalone template is excluded from the public export**; its original and converted hashes, source URL and acquisition instructions remain available. Optional Word regeneration needs an externally acquired template. Neither the repository MIT license nor IEEEtran's LPPL grants rights over that template.

The delivered `ICEE2027_First_Page.docx` is retained as the authors' own manuscript companion, with their explicit sharing authorization. Inspection found their manuscript text, no comments, images or embedded objects, and no shared instructional sequence of eight or more words with the template. [IEEE's conference-template guidance](https://cai.ieee.org/2025/manuscript-templates-for-conference-proceedings/) supports using templates to produce papers and instructs authors to remove guidance text. That intended use is distinct from an unrestricted right to redistribute the standalone instructional template; no such grant is assumed here. The first-page DOCX and final PDF remain byte-for-byte source-faithful.

## Image-pretrained ViT weights

The TCNet without TCN model depends on `google/vit-base-patch16-224`, revision `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3`. [The model card](https://huggingface.co/google/vit-base-patch16-224) labels it Apache-2.0, credits Google Research's ViT work and Ross Wightman's JAX-to-PyTorch conversion through timm, and identifies ImageNet-21k pretraining followed by ImageNet fine-tuning. The pinned local [weight manifest](provenance/pretrained/weights_manifest.json) independently records the same license designation.

Weights are not distributed in this Git repository. Obtain the two immutable-revision files from their original host and verify:

| File | SHA256 |
| --- | --- |
| `config.json` | `abdf73cc4ce79495a83f32a8c9265daa7a1363f5a3efa4704c88a6e7f45ad19d` |
| `model.safetensors` | `1cea07110a4a47edc51420b2dda6f3b8b58e7256e8f44b4ea6aa9696162ccb5d` |

The manifest supplies the pinned download URLs. If weights are redistributed later, preserve the applicable [Apache-2.0 license](https://www.apache.org/licenses/LICENSE-2.0) and upstream notices. A weight license does not license redistribution of ImageNet images; none are packaged.

## Architecture references, excluded sources and dependencies

`part_b_models.py` documents a paper-derived SpatialFilterCNN adaptation and states that original author software was not copied. `research_route1_models.py` and `provenance/research_routes/route1_sources.json` record paper-derived TCNet decisions, differences from EEGViT, and unresolved parity with TCNet author code. These are not claimed to be exact author implementations.

The consulted EEGViT snapshot at commit `03a4730f2fde195e3d1f68091b6a0f5be39a603d` has no license in the retained local snapshot or the inspected [public repository listing](https://github.com/ruiqiRichard/EEGViT). Its source lookup manifest is provenance, not permission to redistribute its Python files. Do not add those reference files without resolving their rights. Consulted TensorFlow reference files carry Apache-2.0 headers but are not required as a runtime TensorFlow dependency for this PyTorch study. The unrelated Zuna third-party source tree is excluded; its top-level license alone is insufficient for all nested third-party files. A few original project-local `c_zuna*.py` adapters remain because of actual imports or frozen hash registries; they do not include the Zuna third-party implementation or weights and do not expand this paper's results.

Installed libraries remain under their own distributions' licenses. Listing requirements does not relicense or vendor them. Preserve dependency notices if redistributing a future environment image. The bibliography attributes research ideas; citation alone is not a software license.
