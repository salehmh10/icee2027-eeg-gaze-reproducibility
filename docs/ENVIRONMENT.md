# Environments and what was actually verified

Do not install packages into the original research environment. Build documents in an isolated environment and treat the GPU environment as a separate, historically recorded dependency set.

| Workflow | Observed runtime | Verification boundary |
| --- | --- | --- |
| Hash and numeric verification | Python 3.12, standard library | Passed without EEG, GPU, weights or package installation |
| Figure regeneration | Python 3.12.3, NumPy 2.5.2, matplotlib 3.11.1 | Both figures regenerated from saved JSON/source |
| PDF checks and DOCX generation | Bundled Python 3.12.16, pypdf 6.21.4, python-docx 1.2.0 | Five-page PDF checked; regenerated DOCX has identical OOXML part contents |
| TeX | Existing MiKTeX `pdflatex` and `bibtex` | Clean four-pass build succeeded |
| Frozen research evaluation | Python 3.12.3, NumPy 2.5.2, torch 2.11.0+cu128, transformers 4.40.2 | Recorded by completed experiments; no research rerun here |

[requirements-paper.txt](../requirements-paper.txt) collects the observed lightweight package versions. During this packaging run, figures and document checks used two already available runtimes; a fresh combined `pip install` was not performed. Requirements are not represented as a verified resolver lock or proof of package-index availability. The original development lock is included where selected by provenance.

[requirements-gpu-recorded.txt](../requirements-gpu-recorded.txt) records the separate research dependencies. Completed replication metadata additionally records safetensors 0.8.0, CUDA 12.8, cuDNN 91900, RTX 3070 Laptop GPU (8 GB), TF32 disabled, `cudnn_benchmark=false` and `cudnn_deterministic=true`. AMP is disabled for Pyramidal/SF and enabled for TCNet/population. Original reports explicitly leave bitwise CUDA replay unverified.

SciPy 1.18.1, threadpoolctl 3.6.0, matplotlib 3.11.1 and the lazy classical-model dependencies scikit-learn 1.9.0/XGBoost 3.4.0 come from inspected import closure and recorded locks. A reference TensorFlow implementation does not make TensorFlow a runtime requirement for this PyTorch package. MNE geometry is vendored as an attributed small asset; using that file does not require installing MNE.

The [machine-readable dependency audit](../audit/dependencies.json) maps imports to source modules, preserves source-hash registry dependencies, and distinguishes external prerequisites. Its [human-readable review](../audit/DEPENDENCIES.md) describes dynamic imports, historical optional branches and runtime barriers. Static closure and syntax checks are useful evidence; they do not certify complete research execution on a new computer.

For matching figures, the original code requests Arial and Times New Roman. A TeX distribution must provide cite, amsmath, amssymb, graphicx, booktabs and url. Faithful Word pagination was originally verified with Microsoft Word on Windows; the packaged DOCX was preserved byte-for-byte. No operating-system-independent Word pagination claim is made.

The public PDF workflow has no Word-template dependency. Optional Word regeneration needs the exact external Transitional template via `--word-template`; [acquisition details](WORD_TEMPLATE.md) explain why the official Strict download cannot simply be renamed.
