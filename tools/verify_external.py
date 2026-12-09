"""Read-only checksum verification for explicitly supplied external inputs.

No download, deserialization, EEG parsing or automatic access to recorded absolute paths.
"""
from pathlib import Path, PureWindowsPath
import argparse, hashlib, json

ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mapping',type=Path,help='JSON object: catalog path -> actual candidate path')
    ap.add_argument('--list',action='store_true',help='List catalog identities without reading candidates')
    args=ap.parse_args()
    catalog=json.loads((ROOT/'provenance/external_artifacts.json').read_text())['files']
    by_path={row['path']:row for row in catalog}
    if args.list:
        print(json.dumps([{'path':r['path'],'sha256':r.get('sha256')} for r in catalog],indent=2));return
    if not args.mapping:ap.error('Supply --mapping or --list; recorded machine paths are never read automatically')
    mapping=json.loads(args.mapping.read_text(encoding='utf-8'));results=[]
    for identity, candidate in mapping.items():
        if identity not in by_path:raise SystemExit(f'Unknown catalog identity: {identity}')
        row=by_path[identity];p=Path(candidate);expected=row.get('sha256')
        status='missing'
        if p.is_file():
            if not expected:status='no_recorded_sha256'
            else:
                with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
                status='match' if digest==expected else 'MISMATCH'
        results.append({'identity':identity,'status':status})
    report={'provided':len(mapping),'catalog_entries':len(catalog),'results':results,
            'scope':'Only supplied candidates were checked; missing catalog entries are not certified'}
    print(json.dumps(report,indent=2))
    if not mapping or any(r['status']!='match' for r in results):raise SystemExit(1)
if __name__=='__main__':main()
