"""Verify package byte integrity, optional original sources, syntax and local docs.

Uses the standard library only; never imports or executes research modules.
"""
from pathlib import Path
import argparse, ast, hashlib, json, re, sys
from urllib.parse import unquote, urlsplit

ROOT=Path(__file__).resolve().parents[1]
EXCLUDED={'.git','.build','__pycache__','.venv','.venv-paper','.venv-gpu'}
MANIFEST='provenance/FILE_MANIFEST.json'
SELF={MANIFEST,'MANIFEST.sha256'}

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def files():
    return sorted(p for p in ROOT.rglob('*') if p.is_file() and
                  not (set(p.relative_to(ROOT).parts)&EXCLUDED) and p.relative_to(ROOT).as_posix() not in SELF)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,help='Optional read-only comparison with original workspace')
    ap.add_argument('--seal',action='store_true',help='Maintainer: create/update package digest inventory after review')
    args=ap.parse_args(); errors=[]
    source_manifest=json.loads((ROOT/'provenance/source_files.json').read_text())
    for row in source_manifest['files']:
        p=ROOT/row['path']
        if not p.is_file() or sha(p)!=row['sha256']:errors.append('source copy mismatch: '+row['path'])
        if args.source:
            original=args.source/row['source_relative_path']
            if not original.is_file() or sha(original)!=row['sha256']:errors.append('original changed: '+row['path'])
    syntax_count=0
    for p in files():
        if p.suffix=='.py':
            try:ast.parse(p.read_text(encoding='utf-8-sig'),filename=p.as_posix());syntax_count+=1
            except SyntaxError as exc:errors.append(str(exc))
        if p.name == 'english_a4_transitional.docx':
            errors.append('standalone Word template must remain external: '+p.relative_to(ROOT).as_posix())
        if p.suffix.lower() in {'.pt','.pth','.ckpt','.safetensors','.npy','.npz','.h5','.hdf5','.mat'}:
            errors.append('unexpected binary research artifact: '+p.relative_to(ROOT).as_posix())
        if p.stat().st_size > 95*1024*1024:errors.append('oversize Git payload: '+p.name)
    link_count=0
    docs=list(ROOT.glob('*.md'))+list((ROOT/'docs').glob('*.md'))+list((ROOT/'audit').glob('*.md'))+list((ROOT/'results').glob('*.md'))
    for p in docs:
        for target in re.findall(r'!?\[[^\]]+\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            target=target.strip('<>'); parsed=urlsplit(target)
            if parsed.scheme or target.startswith('#'):continue
            link_count+=1
            destination=p.parent/unquote(parsed.path)
            pending_seal=args.seal and destination.relative_to(ROOT).as_posix() in SELF
            if not destination.exists() and not pending_seal:errors.append(f'broken local link: {p.name} -> {target}')
    if errors:print(json.dumps({'errors':errors},indent=2));raise SystemExit(1)
    current=files()
    if args.seal:
        payload={'schema':1,'algorithm':'SHA256','self_exclusions':sorted(SELF),
                 'directory_exclusions':sorted(EXCLUDED),'files':[
                     {'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in current]}
        (ROOT/MANIFEST).write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
        (ROOT/'MANIFEST.sha256').write_text(sha(ROOT/MANIFEST)+'  '+MANIFEST+'\n',encoding='ascii')
    inventory=json.loads((ROOT/MANIFEST).read_text())
    if (ROOT/'MANIFEST.sha256').read_text().split()[0]!=sha(ROOT/MANIFEST):errors.append('manifest digest mismatch')
    tracked={x['path'] for x in inventory['files']}
    if tracked!={p.relative_to(ROOT).as_posix() for p in current}:errors.append('missing/unlisted package files')
    for row in inventory['files']:
        p=ROOT/row['path']
        if not p.is_file() or p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:errors.append('package mismatch: '+row['path'])
    print(json.dumps({'ok':not errors,'files':len(inventory['files']),'source_copies':len(source_manifest['files']),
        'source_comparison':bool(args.source),'python_syntax_files':syntax_count,'local_document_links':link_count,
        'research_executed':False,'errors':errors},indent=2))
    if errors:sys.exit(1)

if __name__=='__main__':main()
