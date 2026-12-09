# Contributing

This repository preserves the evidence accompanying a verified manuscript. Useful contributions include clearer documentation, reproducible document builds and reports of discrepancies between the paper and saved records.

Before proposing a change, run:

```sh
python tools/verify_package.py
python tools/verify_numbers.py
python tools/export_results.py --check
python tools/verify_bank_conditions.py
```

Describe the problem, affected paths, exact command and observed result. Do not include raw EEG, subject-level records, credentials, model tensors or private absolute paths in issue text or logs. No new research experiment is required to contribute documentation or package fixes.

Copied research inputs listed in `provenance/source_files.json` preserve original bytes. A correction to research code, the manuscript or an experimental result needs a separately reviewed new source revision and an explicit provenance update. Do not edit a frozen source and overwrite its old hash to make validation pass. Keep new packaging tools separate from original research logic.

For reviewed packaging/documentation changes, a maintainer can run `python tools/verify_package.py --seal`, inspect the full diff, and commit the updated payload manifest with the change. CI verifies the committed seal; it never reseals files. Updating derived result exports uses `python tools/export_results.py --write`, followed by its read-only check.

Author-owned contributions fall under the [MIT scope](LICENSE_STATUS.md). Existing third-party and dataset terms remain applicable. The current public scope and external-file exclusions are recorded in [the release review](docs/RELEASE_CHECKLIST.md).
