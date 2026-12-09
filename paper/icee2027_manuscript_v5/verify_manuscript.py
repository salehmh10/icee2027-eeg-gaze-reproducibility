"""Check delivery artifacts and stored-metric transcription, not model performance."""
from pathlib import Path
import json,re,hashlib,unicodedata
from pypdf import PdfReader
from docx import Document
ROOT=Path(__file__).resolve().parent
audit=json.loads((ROOT/'tables/test_aggregates.json').read_text(encoding='utf8'))
tex=(ROOT/'main.tex').read_text(encoding='utf8')
bib=(ROOT/'references.bib').read_text(encoding='utf8')
pdf=PdfReader(ROOT/'ICEE2027_Manuscript.pdf')
text='\n'.join(p.extract_text() or '' for p in pdf.pages)
cited=set(k.strip() for c in re.findall(r'\\cite\{([^}]+)\}',tex) for k in c.split(','))
defined=set(re.findall(r'@\w+\s*\{\s*([^,]+)',bib))
checks={
 'all_registered_test_runs_complete':audit['progress']['completed']==audit['progress']['total']==140,
 'all_citations_resolve_in_bibliography':cited<=defined,
 'five_page_target':len(pdf.pages)<=5,
 'seven_page_absolute_maximum':len(pdf.pages)<=7,
 'no_unplanned_placeholders':not re.search(r'PENDING|TODO|TBD|PLACEHOLDER|repository URL to be added',tex),
 'author_names_in_pdf':all(x in text for x in ['Saleh Mohammadhasani','Mohammad Bagher Shamsollahi']),
 'a4_pages':all(abs(float(p.mediabox.width)-595.276)<1 and abs(float(p.mediabox.height)-841.89)<1 for p in pdf.pages),
}
table=(ROOT/'tables/main_results.tex').read_text(encoding='utf8')
vals=json.loads((ROOT/'tables/main_results_values.json').read_text(encoding='utf8'))
checks['main_table_32_three_seed_aggregates']=len(vals)==32 and all(x['n_seeds']==3 for x in vals)
checks['main_table_matches_audited_rounding']=all(f"${x['mean']:.2f} \\pm {x['sample_sd']:.2f}$" in table for x in vals)
log=(ROOT/'build/main.log').read_text(encoding='utf8',errors='replace')
checks['no_undefined_references']='undefined references' not in log and 'Citation `' not in log
checks['no_overfull_boxes']='Overfull \\hbox' not in log and 'Overfull \\vbox' not in log
first=json.loads((ROOT/'build/first_page_content.json').read_text(encoding='utf8'))
word=Document(ROOT/'ICEE2027_First_Page.docx')
word_text='\n'.join(p.text for p in word.paragraphs)
def normalized(s):
 return re.sub(r'[^a-z0-9]','',unicodedata.normalize('NFKC',s).lower())
blocks=[first['title'],first['abstract'],first['keywords']]+[x['text'] for x in first['blocks']]
checks['word_contains_every_first_page_content_block']=all(normalized(x) in normalized(word_text) for x in blocks)
checks['pdf_first_page_contains_matching_content']=all(normalized(x) in normalized(pdf.pages[0].extract_text()) for x in blocks)
word_pdf=PdfReader(ROOT/'rendered/first_page_word.pdf')
checks['word_companion_renders_to_one_page']=len(word_pdf.pages)==1
checks['all_twenty_references_used']=len(cited)==20
checks['acknowledgment_present']='OpenAI Codex' in text and 'ACKNOWLEDGMENT' in text
checks['apostrophe_typo_fixed']="model\\'s" not in tex and 'model\u015b' not in text
fonts={}
def inspect_resources(res):
 for ref in res.get('/Font',{}).values():
  font=ref.get_object()
  name=str(font.get('/BaseFont','unknown'))
  descriptor=font.get('/FontDescriptor')
  if descriptor is None and '/DescendantFonts' in font:
   descriptor=font['/DescendantFonts'][0].get_object().get('/FontDescriptor')
  descriptor=descriptor.get_object() if descriptor else {}
  fonts[name]={'type':str(font.get('/Subtype')),'embedded':any(k in descriptor for k in ['/FontFile','/FontFile2','/FontFile3'])}
 for ref in res.get('/XObject',{}).values():
  obj=ref.get_object()
  if '/Resources' in obj:inspect_resources(obj['/Resources'])
for page in pdf.pages:inspect_resources(page['/Resources'])
checks['all_pdf_fonts_embedded']=all(x['embedded'] for x in fonts.values())
checks['no_type3_fonts']=all(x['type']!='/Type3' for x in fonts.values())
out={'checks':checks,'pdf_pages':len(pdf.pages),'cited_reference_count':len(cited),'cited_keys':sorted(cited),'hashes':{}}
out['fonts']=fonts
out['release_statement']='Public code and experiment-artifact release upon publication; no visible URL placeholder.'
for f in [ROOT/'main.tex',ROOT/'references.bib',ROOT/'ICEE2027_Manuscript.pdf',ROOT/'ICEE2027_First_Page.docx',ROOT/'review/protocol_audit.json',ROOT/'figures/architecture.pdf',ROOT/'figures/data_efficiency.pdf']:
 if f.exists():out['hashes'][str(f.relative_to(ROOT))]=hashlib.sha256(f.read_bytes()).hexdigest()
(ROOT/'VERIFICATION.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps(out,indent=2))
assert all(checks.values()), 'One or more delivery checks failed'
