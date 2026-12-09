ICEE 2027 manuscript source - revision 5, 9 December 2026

Title: Gaze-Conditioned EEG Synthesis for Data-Efficient Gaze Regression
Authors: Saleh Mohammadhasani and Mohammad Bagher Shamsollahi

Build from this directory:
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
  bibtex main
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
  pdflatex -interaction=nonstopmode -halt-on-error main.tex

Required standard TeX packages: cite, amsmath, amssymb, graphicx, booktabs, url.
The unmodified IEEEtran class and bibliography style come from the official ICEE
template archives. A4 conference mode uses standard margins and 10 pt body.
The ZIP includes main.bbl; regenerate with BibTeX after bibliography edits.
The final paper is five pages, with Figure 1 on page 2.

Optional regeneration from stored audited results:
  python make_tables.py       (standard library)
  python make_figures.py      (matplotlib, numpy; calls make_architecture.py)
  python make_first_page.py   (python-docx; template and first-page JSON included)

The editable first-page Word companion matches PDF page one; Word and LaTeX
line breaks differ. It was rendered and inspected using Microsoft Word.

Revision 5 adds moderate architectural detail to the compact Figure 1:
25-sample patching, model width, six axial blocks with temporal/channel attention,
spectral insertion points, memory size and position, overlap decoding, and the
Euler state update. The diagram and its caption were checked against the model.
The two small insets inside the core describe component insertion points; they
are not serial processing stages. All waveform traces are schematic.

Figure regeneration:
  python make_architecture.py          -> figures/architecture.pdf/.svg/.png
  python make_architecture_detailed.py -> figures/architecture_detailed.pdf/.svg/.png
The second script produces the separately retained detailed alternative.
SVG text remains editable; PDF fonts are embedded.

These manuscript scripts do not train, generate EEG or evaluate a model.
The figure source and caption were revised relative to revision 4.
Reference 17 was subsequently verified with its publisher and Crossref DOI record;
96 is now labeled as an article number, and the issue and DOI are printed.
Research code, scientific results, other references and author details are unchanged.
No experiments, public-repository creation or conference submission were run.
The authors have authorized a future public code/artifact release upon
publication. Replace the availability sentence when the actual URL is supplied.
