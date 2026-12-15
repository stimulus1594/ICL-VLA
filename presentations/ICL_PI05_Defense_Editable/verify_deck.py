from pathlib import Path
import hashlib
import json
import math
import re
import zipfile
from lxml import etree
from pptx import Presentation
import pymupdf

ROOT=Path(__file__).resolve().parent
PPT=ROOT/'ICL_PI05_Defense_Editable.pptx'
PDF=ROOT/'ICL_PI05_Defense_Editable.pdf'
M={'c':'http://schemas.openxmlformats.org/drawingml/2006/chart','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
planned=json.loads((ROOT/'chart_data.json').read_text())
content=json.loads((ROOT/'slide_content.json').read_text())
notes=(ROOT/'speech.md').read_text()
assert len(re.findall(r'^## Slide \d+:',notes,re.M))==20
prs=Presentation(PPT)
assert len(prs.slides)==20
assert abs(prs.slide_width/prs.slide_height-16/9)<.0001
for i,sl in enumerate(prs.slides,1):
    assert sl.has_notes_slide
    note=sl.notes_slide.notes_text_frame.text
    assert len(note.strip())>120,(i,'notes too short')
normal=lambda t:re.sub(r'\s+','',t)
pdf=pymupdf.open(PDF)
assert len(pdf)==20
for i,row in enumerate(content):
    if i>0:
        assert normal(row['title']) in normal(pdf[i].get_text()),(i+1,'PDF title missing')
alltext='\n'.join(p.get_text() for p in pdf)
assert not re.search(r'lorem|\bTODO\b|Click to add|单击此处',alltext,re.I)
chart_details=[]
with zipfile.ZipFile(PPT) as z:
    names=sorted([n for n in z.namelist() if re.fullmatch(r'ppt/charts/chart\d+\.xml',n)],key=lambda n:int(re.search(r'(\d+)\.xml',n).group(1)))
    assert len(names)==len(planned)==7
    embeds=[n for n in z.namelist() if n.startswith('ppt/embeddings/') and n.endswith('.xlsx')]
    assert len(embeds)==7
    for name,expected in zip(names,planned):
        root=etree.fromstring(z.read(name))
        series=root.xpath('//c:ser',namespaces=M)
        assert len(series)==len(expected['data']),name
        got=[]
        for se,ex in zip(series,expected['data']):
            vals=[float(v) for v in se.xpath('./c:val/c:numRef/c:numCache/c:pt/c:v/text()',namespaces=M)]
            labels=se.xpath('./c:cat/c:strRef/c:strCache/c:pt/c:v/text()',namespaces=M)
            if not labels:
                labels=se.xpath('./c:cat/c:multiLvlStrRef/c:multiLvlStrCache/c:lvl/c:pt/c:v/text()',namespaces=M)
            assert len(vals)==len(ex['values']) and all(math.isclose(a,b,abs_tol=1e-9) for a,b in zip(vals,ex['values'])),(name,vals,ex['values'])
            expected_labels=ex['labels']
            if len(expected_labels)==1 and isinstance(expected_labels[0],list):
                expected_labels=expected_labels[0]
            assert labels==expected_labels,(name,labels,expected_labels)
            got.append({'name':ex['name'],'labels':labels,'values':vals})
        chart_details.append({'part':name,'slide':expected['slide'],'series':got})
    notes_parts=[n for n in z.namelist() if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml',n)]
    assert len(notes_parts)==20
    native_textboxes=sum(len(etree.fromstring(z.read(n)).xpath('//a:t',namespaces=M)) for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml',n))
    assert native_textboxes>100
v=(ROOT/'office_validation.log').read_text()
assert 'All validations PASSED!' in v
preview=json.loads((ROOT/'preview_manifest.json').read_text())
assert preview['pdf_sha256']==hashlib.sha256(PDF.read_bytes()).hexdigest()
for row in preview['pages']:
    assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()==row['sha256']
qa={'status':'structural_and_data_checks_passed','slide_count':20,'speaker_notes':20,'native_charts':7,
    'embedded_spreadsheets':7,'native_text_runs':native_textboxes,'aspect_ratio':'16:9',
    'office_validator':'All validations PASSED!','all_pdf_titles_present':True,'placeholder_text_found':False,
    'chart_cache_matches_source_data':True,'chart_details':chart_details,
    'pptx_sha256':hashlib.sha256(PPT.read_bytes()).hexdigest(),'pdf_sha256':hashlib.sha256(PDF.read_bytes()).hexdigest(),
    'visual_review':'pending final full-resolution inspection'}
(ROOT/'QA_CHECKS.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in qa.items() if k!='chart_details'},ensure_ascii=False))
