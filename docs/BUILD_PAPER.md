# Build the paper from saved results

This workflow reads packaged saved summaries and does not need EEG, split arrays, pretrained weights or CUDA. Use Python 3.12+, NumPy, matplotlib, pypdf and optional python-docx; recorded versions are in [the environment guide](ENVIRONMENT.md). Install them into a new environment, not into an existing research environment. A clean installation from package indexes was not tested during packaging.

## Build command

From the repository root:

```sh
python tools/build_paper.py --output .build/paper
```

Choose a new output path on each run. `--word --word-template /path/to/english_a4_transitional.docx` regenerates the editable first page using an authorized external template. The default PDF build needs no Word template. `--keep-figures` uses the delivered vector figures and avoids NumPy/matplotlib. `--figure-python /path/to/python` allows a separate figure environment. The tool copies frozen manuscript inputs into the new output folder, runs `make_tables.py`, `make_figures.py` (which calls **make_architecture.py**), `make_architecture_detailed.py` for the optional detailed alternative, optionally `make_first_page.py`, then runs:

```text
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The resulting `main.pdf`, optional DOCX, regenerated table/figures, command logs and `build_report.json` stay in the output directory. The delivered files under `paper/icee2027_manuscript_v5/` remain unchanged.

## Requirements and portability

TeX requires `cite`, `amsmath`, `amssymb`, `graphicx`, `booktabs`, `url`, and the supplied unchanged IEEEtran class/style. A MiKTeX installation was used for the successful package build. Figure code requests Arial and Times New Roman and uses matplotlib's math fonts. Install those fonts legally for matching layout; substitutions on another platform can change figure geometry. The exact-layout claim applies to the recorded build host, not every operating system.

`build/first_page_content.json` and unchanged `make_first_page.py` are included. The required standalone `template/english_a4_transitional.docx` is external to the public payload and all public history. [Word acquisition instructions](WORD_TEMPLATE.md) distinguish the official Strict file from the exact historical Transitional copy. The wrapper validates the supplied template SHA256 before creating output. DOCX creation uses python-docx; faithful pagination/rendering was originally checked using Microsoft Word on Windows. DOCX regeneration is not a platform-independent pagination guarantee. The package keeps the verified final DOCX; the build compares the regenerated document's OOXML content separately in the recorded validation.

## Verified outcome

The clean build regenerated both figures, including editable `architecture.svg`, and the main table. The output had five A4 pages, identical extracted text on every page, no undefined references and no overfull boxes. All five rendered pages were visually inspected. [Validation details](../audit/VALIDATION.md) distinguish this result from an unperformed research rerun. PDF/SVG timestamps and ZIP metadata can change hashes; compare content and rendered pages rather than expecting byte-identical newly built files.

Do not execute the original `verify_manuscript.py` in the frozen manuscript folder: it writes `VERIFICATION.json` and expects historical build/render files. It is preserved for provenance. The separate `tools/build_paper.py` performs the portable package checks without modifying the frozen delivery.
