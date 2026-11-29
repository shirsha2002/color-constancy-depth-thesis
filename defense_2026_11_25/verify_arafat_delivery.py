from pathlib import Path
import hashlib
import json
import zipfile
from PIL import Image
from lxml import etree as ET
from docx import Document
from revise_arafat_deck import CONTENT, SOURCE, FINAL, ROOT

base = ROOT / 'defense_2026_11_25/.build/arafat_revision'
target = base / 'word_expanded_final'
target.mkdir(exist_ok=True)
for number in (1, 2):
    Image.open(base / 'word_native' / f'page-{number}.png').save(target / f'page-{number}.png')
doc = ROOT / 'output/arafat made pdf/Color_Constancy_Thesis_Progress_Speaking_Script_Expanded.docx'
document = Document(doc)
text = '\n'.join(p.text for p in document.paragraphs)
assert all(s['script'] in text for s in CONTENT['slides'])
with zipfile.ZipFile(doc) as archive:
    for name in ('word/styles.xml', 'word/document.xml'):
        assert not ET.fromstring(archive.read(name)).xpath('//*[local-name()="pBdr"]')
for paragraph in document.paragraphs:
    for run in paragraph.runs:
        assert run.font.color.rgb is None or str(run.font.color.rgb) == '000000'
preservation = json.loads((base / 'preservation_verification.json').read_text())
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == preservation['source_sha256']
assert hashlib.sha256(FINAL.read_bytes()).hexdigest() == preservation['revised_sha256']
native = json.loads((base / 'native_notes_verification.json').read_text(encoding='utf-8-sig'))
assert native['status'] == 'PASS'
word = json.loads((base / 'word_native/render.json').read_text(encoding='utf-8-sig'))
assert word['pages'] == 2
assert word['source_sha256'] == hashlib.sha256(doc.read_bytes()).hexdigest()
diff = json.loads((base / 'slide_visual_diff.json').read_text())
assert all(diff[str(i)]['identical'] for i in (1, 2, 3, 5))
result = {
    'status': 'PASS', 'slides': 6, 'speaker_scripts_in_notes': 6,
    'original_animation_effects_preserved': sum(s['main_effects'] for s in native['slides']),
    'source_original_unchanged': True, 'unchanged_slides_pixel_identical': [1, 2, 3, 5],
    'changed_slide_text': [4, 6],
    'spoken_words': sum(len(s['script'].split()) for s in CONTENT['slides']),
    'target_seconds': sum(s['seconds'] for s in CONTENT['slides']), 'word_pages': 2, 'word_script_matches_notes': True,
    'word_black_text_no_title_rule': True, 'pptx': str(FINAL.resolve()), 'docx': str(doc.resolve())
}
(base / 'final_delivery_verification.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
