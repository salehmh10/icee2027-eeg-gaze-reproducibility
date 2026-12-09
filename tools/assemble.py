"""Copy a reviewed allow-list from a source workspace. Never runs research code.

Existing different files are refused. Source bytes and relative paths are retained.
Run only when assembling, not to verify a downloaded package.
"""
from pathlib import Path
import argparse, hashlib, json, shutil

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = 'paper/icee2027_manuscript_v5'
EXTERNAL_ONLY = {'reports/external_transfer_part3_20261205/verified_manifest.json', 'artifacts/research_final_test_v2/prepared.json'}

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--selection', type=Path)
    args = ap.parse_args()
    source = args.source.resolve()
    if source == ROOT:
        raise SystemExit('Source must be the original workspace, not this package')
    selected = {}
    def add(p, why):
        if str(p).replace('\\', '/').endswith('/template/english_a4_transitional.docx'):
            raise ValueError('Standalone Word template is an external public-release dependency')
        selected.setdefault(str(p).replace('\\', '/'), []).append(why)
    main_files = ['main.tex','references.bib','IEEEtran.cls','IEEEtran.bst',
                  'ICEE2027_Manuscript.pdf','ICEE2027_First_Page.docx',
                  'make_tables.py','make_figures.py','make_architecture.py','make_architecture_detailed.py','make_first_page.py',
                  'verify_manuscript.py','README_SOURCE.txt','AUTHOR_METADATA.json',
                  'DELIVERY_MANIFEST.json','VERIFICATION.json','build/first_page_content.json',
                  'build/main.bbl',
                  'provenance/template_sources.json','review/source_package_check.json',
                  'review/architecture_geometry.json','review/architecture_detailed_geometry.json',
                  'review/architecture_review.md','review/architecture_detailed_routing_review.md',
                  'review/v4_to_v5_main.diff','review/v4_preservation_hashes.json','review/reference17_check.json']
    for name in main_files:
        add(f'{MANUSCRIPT}/{name}', 'verified v5 manuscript and build/provenance input')
    for sub in ['figures','tables']:
        for p in (source/MANUSCRIPT/sub).iterdir():
            if p.is_file(): add(p.relative_to(source).as_posix(), 'v5 figure/table')
    frozen = 'artifacts/c_icee_frozen_test_v1'
    for name in ['summary.json','frozen_manifest.json']:
        add(f'{frozen}/{name}', 'final result authority')
    manifest = json.loads((source/frozen/'frozen_manifest.json').read_text())
    expected = {}
    for group in ['source_sha256','provenance_sha256']:
        for name, digest in manifest[group].items():
            if name in EXTERNAL_ONLY: continue
            add(name, f'frozen manifest {group}')
            expected[name] = digest
    for job in manifest['jobs']:
        add(job['report_path'], 'frozen source training report')
        expected[job['report_path']] = job['report_sha256']
        add(f"{frozen}/runs/{job['job_id']}/record.json", 'completed evaluation record')
    if args.selection:
        obj = json.loads(args.selection.read_text(encoding='utf-8'))
        for item in obj:
            if isinstance(item, str): add(item, 'reviewed dependency selection')
            else: add(item['path'], item.get('reason', 'reviewed dependency selection'))
    dest_manifest = ROOT/'provenance/source_files.json'
    old = json.loads(dest_manifest.read_text()) if dest_manifest.exists() else {'files':[]}
    entries = {x['path']:x for x in old['files']}
    for name, reasons in sorted(selected.items()):
        src = (source/name).resolve()
        dst = (ROOT/name).resolve()
        if not src.is_relative_to(source) or not dst.is_relative_to(ROOT):
            raise ValueError(f'Out of root: {name}')
        if not src.is_file(): raise FileNotFoundError(name)
        if src.suffix.lower() in {'.pt','.pth','.ckpt','.safetensors','.npy','.npz','.mat','.h5','.hdf5'}:
            raise ValueError(f'Forbidden large/private artifact: {name}')
        digest = sha(src)
        if name in expected and digest != expected[name]:
            raise ValueError(f'Frozen source hash mismatch: {name}')
        if dst.exists() and sha(dst) != digest:
            raise ValueError(f'Refusing to overwrite existing different file: {name}')
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists(): shutil.copy2(src, dst)
        assert sha(dst) == digest
        entries[name] = {'path':name,'source_relative_path':name,'sha256':digest,
                         'bytes':src.stat().st_size,'transformation':'none',
                         'reasons':sorted(set(reasons + entries.get(name,{}).get('reasons',[])))}
    dest_manifest.parent.mkdir(parents=True, exist_ok=True)
    dest_manifest.write_text(json.dumps({'schema':1,'source_root':'original research workspace',
        'path_policy':'original relative paths, exact bytes; no source transformations',
        'files':list(entries.values())},indent=2)+'\n',encoding='utf-8')
    print(f'Verified {len(selected)} selected inputs; {len(entries)} total source copies')

if __name__ == '__main__': main()
