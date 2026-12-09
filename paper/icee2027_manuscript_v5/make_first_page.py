"""Build an editable first-page Word companion using the official template styles."""
from pathlib import Path
from copy import deepcopy
import json
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT/'build/first_page_content.json').read_text(encoding='utf8'))
doc = Document(ROOT/'template/english_a4_transitional.docx')
prototypes = {}
for p in doc.paragraphs:
    if p.style.name not in prototypes:
        prototypes[p.style.name] = deepcopy(p._p)
title_sect = deepcopy(doc.sections[0]._sectPr)
body_sect = deepcopy(doc.sections[3]._sectPr)
for sect in [title_sect, body_sect]:
    for tag in ['headerReference','footerReference','titlePg']:
        for child in list(sect.findall(qn('w:'+tag))):sect.remove(child)
body = doc._element.body
for child in list(body):body.remove(child)

def para(text, style, bold_label=None):
    element = deepcopy(prototypes.get(style,prototypes['Normal']))
    for child in list(element):
        if child.tag != qn('w:pPr'):element.remove(child)
    pr = element.find(qn('w:pPr'))
    if pr is not None:
        for tag in ['sectPr','framePr']:
            for child in list(pr.findall(qn('w:'+tag))):pr.remove(child)
    body.append(element)
    p = Paragraph(element,doc._body)
    p.style=doc.styles[style]
    if bold_label:
        p.add_run(bold_label).bold=True
        p.add_run(text)
    else:p.add_run(text)
    return p

para(data['title'],'paper title')
para('Saleh Mohammadhasani* and Mohammad Bagher Shamsollahi','Author')
para('Department of Electrical Engineering, Sharif University of Technology\nTehran, Iran\nsaleh.hasani83@sharif.edu, mbshams@sharif.edu\n*Corresponding author','Affiliation')
break_p = OxmlElement('w:p');pr=OxmlElement('w:pPr');pr.append(title_sect);break_p.append(pr);body.append(break_p)
para(data['abstract'],'Abstract',bold_label='Abstract—')
para(data['keywords'],'Keywords',bold_label='Keywords—')
for block in data['blocks']:
    para(block['text'], {'heading':'Heading 1','subheading':'Heading 2'}.get(block['type'],'Body Text'))
body.append(body_sect)
doc.core_properties.title=data['title']
doc.core_properties.author='Saleh Mohammadhasani; Mohammad Bagher Shamsollahi'
doc.core_properties.subject='First page of the ICEE 2027 manuscript'
doc.core_properties.comments='Prepared from the official ICEE A4 Word template. First-page text matches the LaTeX manuscript.'
doc.save(ROOT/'ICEE2027_First_Page.docx')
print('Saved editable first-page Word file')
