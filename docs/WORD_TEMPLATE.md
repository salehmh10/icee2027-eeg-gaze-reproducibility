# Optional Word regeneration

The public repository includes the authors' final first-page DOCX and its unchanged builder. The separate conference instructional template is not distributed because an explicit open redistribution license was not established. It is absent from the entire public Git history. Its original hash and provenance remain recorded; the private pre-release archive retains the original package.

**PDF reconstruction needs no Word template.** Run `python tools/build_paper.py --output .build/paper`. Reading/editing the delivered [first page](../paper/icee2027_manuscript_v5/ICEE2027_First_Page.docx) also requires no separate template.

For an exact historical Word rebuild, obtain the authorized working template and pass its local path explicitly:

```sh
python tools/build_paper.py --output .build/paper-with-word --word --word-template /path/to/english_a4_transitional.docx
```

The helper checks SHA256 before creating output and copies the template only into that ignored build directory. It never downloads the template or edits the original manuscript builder.

## Acquisition and exact identity

The conference supplies the [official A4 Word template](https://iceeconf.ir/Areas/Panel/Hamayesh/7/Files/a4_.docx). The historically downloaded file is **Strict OOXML**, 30,552 bytes, SHA256 `9d0153f7121508f585eff77c6fc112234a9d289c0390bf54a5296d15d01b04d3`.

The original manuscript workflow opened that file in Microsoft Word and saved a **Transitional OOXML** working copy. That converted file is 35,285 bytes, SHA256 `cdbc9750e1fcdcc490055e04751a00123b04702ab35803efdc7055cd83a0fcd7`. The builder uses its style prototypes and four section definitions. Simply renaming the downloaded Strict file is not a conversion and is not accepted.

Microsoft Word version and ZIP metadata can change conversion bytes. A newly converted file is not promised to match the historical digest. If exact reconstruction is needed, request the authorized historical working copy from the authors or their authorized archive; no public template mirror is supplied. A different template needs a separately reviewed build adaptation with its own provenance, not replacement of the expected hash.

[Template provenance](../paper/icee2027_manuscript_v5/provenance/template_sources.json) preserves both identities and official URLs. [Third-party notices](../THIRD_PARTY_NOTICES.md) distinguish this template from the separately licensed IEEEtran LaTeX class/style and the authors' own manuscript.
