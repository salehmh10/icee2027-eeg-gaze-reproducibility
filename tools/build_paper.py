"""Rebuild publication assets in a new directory using saved results only."""
from pathlib import Path
import argparse, datetime, hashlib, importlib.metadata, json, os, re, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT/'paper/icee2027_manuscript_v5'

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, help='Must not already exist; default .build/paper-TIMESTAMP')
    ap.add_argument('--figure-python', default=sys.executable, help='Python with matplotlib and NumPy')
    ap.add_argument('--keep-figures', action='store_true', help='Use delivered figures; still regenerates tables')
    ap.add_argument('--word', action='store_true', help='Regenerate editable DOCX (python-docx required)')
    ap.add_argument('--word-template', type=Path, help='Authorized historical Transitional DOCX; required with --word in public package')
    args = ap.parse_args()
    if args.word_template and not args.word:
        raise SystemExit('--word-template requires --word')
    template = None
    if args.word:
        template = (args.word_template or PAPER/'template/english_a4_transitional.docx').resolve()
        if not template.is_file():
            raise SystemExit('Word regeneration requires an external authorized template: use --word-template PATH; see docs/WORD_TEMPLATE.md. Omit --word for the PDF build.')
        expected = 'cdbc9750e1fcdcc490055e04751a00123b04702ab35803efdc7055cd83a0fcd7'
        if hashlib.sha256(template.read_bytes()).hexdigest() != expected:
            raise SystemExit('Word template SHA256 mismatch; do not rename the official Strict template as the historical Transitional template. See docs/WORD_TEMPLATE.md.')
    from pypdf import PdfReader
    out = (args.output or ROOT/'.build'/('paper-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))).resolve()
    if out.exists(): raise SystemExit('Refusing an existing output directory; use a fresh --output')
    if out == ROOT or out.is_relative_to(PAPER): raise SystemExit('Cannot build inside frozen sources')
    for tool in ['pdflatex','bibtex']:
        if not shutil.which(tool): raise SystemExit(f'Missing {tool}; install a TeX distribution first')
    shutil.copytree(PAPER, out)
    if template is not None:
        target = out/'template/english_a4_transitional.docx'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(template, target)
    # Start with no delivered typeset PDF or generated table. Keep source JSON.
    for name in ['ICEE2027_Manuscript.pdf','tables/main_results.tex','tables/main_results_values.json','build/main.bbl']:
        (out/name).unlink(missing_ok=True)
    if not args.keep_figures:
        for p in (out/'figures').iterdir(): p.unlink()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=str(out/'mplconfig'))
    commands=[]
    def run(cmd):
        result=subprocess.run(cmd,cwd=out,env=env,capture_output=True,text=True,errors='replace')
        name=f'command-{len(commands)+1:02}.log'
        (out/name).write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
        commands.append({'command':[Path(cmd[0]).name,*cmd[1:]],'exit_code':result.returncode,'log':name})
        if result.returncode: raise RuntimeError(f'Command failed; inspect {out/name}')
    run([sys.executable,'make_tables.py'])
    if not args.keep_figures:
        run([args.figure_python,'make_figures.py'])
        if (out/'make_architecture_detailed.py').exists():
            run([args.figure_python,'make_architecture_detailed.py'])
    if args.word: run([sys.executable,'make_first_page.py'])
    for cmd in [['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex'],
                ['bibtex','main'],
                ['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex'],
                ['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex']]: run(cmd)
    original=PdfReader(PAPER/'ICEE2027_Manuscript.pdf'); rebuilt=PdfReader(out/'main.pdf')
    log=(out/'main.log').read_text(encoding='utf-8',errors='replace')
    checks={'five_pages':len(rebuilt.pages)==5,
            'same_page_text':len(original.pages)==len(rebuilt.pages) and all(a.extract_text()==b.extract_text() for a,b in zip(original.pages,rebuilt.pages)),
            'a4':all(abs(float(p.mediabox.width)-595.276)<1 and abs(float(p.mediabox.height)-841.89)<1 for p in rebuilt.pages),
            'no_undefined_references':not re.search(r'undefined references|Citation .* undefined|Reference .* undefined',log),
            'no_overfull_boxes':not re.search(r'Overfull \\[hv]box',log),
            'table_bytes_identical':(out/'tables/main_results.tex').read_bytes()==(PAPER/'tables/main_results.tex').read_bytes()}
    # Matplotlib timestamps make PDF byte identity inappropriate; text and rendering are checked separately.
    report={'commands':commands,'checks':checks,'pages':len(rebuilt.pages),
            'research_executed':False,'figures_regenerated':not args.keep_figures,
            'word_regenerated':args.word,'external_word_template_sha256':expected if template is not None else None,'python':sys.version,
            'packages':{p:importlib.metadata.version(p) for p in ['pypdf']},
            'pdf_sha256':hashlib.sha256((out/'main.pdf').read_bytes()).hexdigest()}
    (out/'build_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2));print(f'Output: {out}')
    if not all(checks.values()): raise SystemExit('Build verification failed')

if __name__=='__main__': main()
