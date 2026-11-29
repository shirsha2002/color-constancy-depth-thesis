"""Patch slide text and add notes without round-tripping the animated deck."""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import re
from xml.sax.saxutils import escape
import zipfile

from lxml import etree as ET
from pptx import Presentation
from pptx.dml.color import RGBColor as PptColor
from pptx.util import Pt as PptPt
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'output/arafat made pdf'
BUILD = ROOT / 'defense_2026_11_25/.build/arafat_revision'
SOURCE = OUT / 'Color_Constancy_Thesis_Progress.pptx'
FINAL = OUT / 'Color_Constancy_Thesis_Progress_Expanded_With_Notes.pptx'
CONTENT = json.loads((Path(__file__).parent / 'arafat_speaker_content.json').read_text(encoding='utf-8'))
NS = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
      'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def append_xml(data, close, element):
    text = data.decode('utf-8')
    assert text.count(close) == 1
    return text.replace(close, element + close).encode('utf-8')


def patch_text(data, replacements):
    text = data.decode('utf-8')
    for old, new in replacements:
        previous = '<a:t>' + escape(old) + '</a:t>'
        updated = '<a:t>' + escape(new) + '</a:t>'
        assert text.count(previous) == 1, old
        text = text.replace(previous, updated)
    return text.encode('utf-8')


def notes_donor():
    deck = Presentation()
    for item in CONTENT['slides']:
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        frame = slide.notes_slide.notes_text_frame
        frame.clear()
        parts = [f"Slide {item['number']} {item['heading']} - target {item['seconds']} seconds",
                 item['script'], 'Presenter cue - do not read aloud', item['cue']]
        for index, text in enumerate(parts):
            paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            paragraph.text = text
            paragraph.font.name = 'Arial'
            paragraph.font.size = PptPt(14 if index in (0, 2, 3) else 18)
            paragraph.font.color.rgb = PptColor(0, 0, 0)
            paragraph.font.bold = index in (0, 2)
            paragraph.space_after = PptPt(9)
    target = BUILD / 'notes_donor.pptx'
    deck.save(target)
    return target


def build_pptx():
    original_hash = sha(SOURCE)
    donor_path = notes_donor()
    modified = {}
    added = {}
    replacements = {
        4: [('the gate never sees labels,', 'gate inputs exclude targets,'),
            ('test errors or the damage type', 'test errors and damage labels')],
        6: [('Your decision, please', 'Next milestone'),
            ('The model now outputs one light color, not a depth map.',
             'Validate fusion with stronger controls and longer runs.'),
            ('How should it connect to the registered monocular depth title?',
             'Confirm its role in the registered monocular depth thesis.')]
    }
    with zipfile.ZipFile(SOURCE) as source, zipfile.ZipFile(donor_path) as donor:
        assert not any(n.startswith('ppt/notesSlides/') for n in source.namelist())
        for number, changes in replacements.items():
            name = f'ppt/slides/slide{number}.xml'
            modified[name] = patch_text(source.read(name), changes)
        master_name = 'ppt/notesMasters/notesMaster1.xml'
        added[master_name] = donor.read(master_name)
        master_rels_name = 'ppt/notesMasters/_rels/notesMaster1.xml.rels'
        master_rels = donor.read(master_rels_name)
        rel_root = ET.fromstring(master_rels)
        assert len(rel_root) == 1 and rel_root[0].get('Type').endswith('/theme')
        theme_name = 'ppt/' + rel_root[0].get('Target').removeprefix('../')
        added['ppt/theme/notesTheme1.xml'] = donor.read(theme_name)
        added[master_rels_name] = master_rels.replace(rel_root[0].get('Target').encode(), b'../theme/notesTheme1.xml')
        for number in range(1, 7):
            for name in (f'ppt/notesSlides/notesSlide{number}.xml',
                         f'ppt/notesSlides/_rels/notesSlide{number}.xml.rels'):
                added[name] = donor.read(name)
            name = f'ppt/slides/_rels/slide{number}.xml.rels'
            modified[name] = append_xml(source.read(name), '</Relationships>',
                f'<Relationship Id="rIdNotes{number}" Type="{NS["r"]}/notesSlide" Target="../notesSlides/notesSlide{number}.xml"/>')
        presentation = source.read('ppt/presentation.xml').decode('utf-8')
        assert '<p:notesMasterIdLst>' not in presentation
        modified['ppt/presentation.xml'] = presentation.replace('</p:sldMasterIdLst>',
            '</p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="rIdNotesMaster1"/></p:notesMasterIdLst>').encode('utf-8')
        name = 'ppt/_rels/presentation.xml.rels'
        modified[name] = append_xml(source.read(name), '</Relationships>',
            f'<Relationship Id="rIdNotesMaster1" Type="{NS["r"]}/notesMaster" Target="notesMasters/notesMaster1.xml"/>')
        types = '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>'
        types += '<Override PartName="/ppt/theme/notesTheme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'
        for number in range(1, 7):
            types += f'<Override PartName="/ppt/notesSlides/notesSlide{number}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
        modified['[Content_Types].xml'] = append_xml(source.read('[Content_Types].xml'), '</Types>', types)
        assert not set(added) & set(source.namelist())
        with zipfile.ZipFile(FINAL, 'w', zipfile.ZIP_DEFLATED) as output:
            for info in source.infolist():
                output.writestr(info, modified.get(info.filename, source.read(info.filename)))
            for name, data in added.items():
                output.writestr(name, data)
    assert sha(SOURCE) == original_hash
    with zipfile.ZipFile(SOURCE) as source, zipfile.ZipFile(FINAL) as final:
        assert final.testzip() is None
        for name in final.namelist():
            if name.endswith(('.xml', '.rels')):
                ET.fromstring(final.read(name))
        unchanged = [name for name in source.namelist() if name not in modified]
        assert all(source.read(n) == final.read(n) for n in unchanged)
        for i in range(1, 7):
            name = f'ppt/slides/slide{i}.xml'
            previous, updated = source.read(name), final.read(name)
            if i in replacements:
                restored = patch_text(updated, [(new, old) for old, new in replacements[i]])
                assert restored == previous
            else:
                assert previous == updated
            for pattern in (rb'<p:timing\b.*?</p:timing>', rb'<mc:AlternateContent\b.*?</mc:AlternateContent>'):
                assert re.findall(pattern, previous, flags=re.S) == re.findall(pattern, updated, flags=re.S)
    imported = Presentation(str(FINAL))
    assert len(imported.slides) == 6
    for item, slide in zip(CONTENT['slides'], imported.slides):
        assert item['script'] in slide.notes_slide.notes_text_frame.text
    return {'source_sha256': original_hash, 'revised_sha256': sha(FINAL),
            'original_parts_unchanged': len(unchanged), 'modified_original_parts': sorted(modified),
            'new_notes_parts': sorted(added), 'animation_xml_byte_identical_all_slides': True,
            'all_media_and_original_themes_byte_identical': True, 'only_slide_text_changed': [4, 6],
            'notes_scripts_verified': 6}


def build_word():
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin, section.bottom_margin = Inches(.65), Inches(.65)
    section.left_margin, section.right_margin = Inches(.8), Inches(.8)
    for style in document.styles:
        if style.type in (1, 2):
            style.font.name = 'Arial'
            style.font.color.rgb = RGBColor(0, 0, 0)
        for border in style.element.xpath('.//w:pBdr'):
            border.getparent().remove(border)
    normal = document.styles['Normal']
    normal.font.size = Pt(14)
    normal.font.bold = False
    normal.paragraph_format.line_spacing = 1.12
    normal.paragraph_format.space_after = Pt(8)
    document.styles['Title'].font.size = Pt(18)
    document.styles['Title'].font.bold = True
    document.styles['Title'].paragraph_format.space_after = Pt(6)
    document.styles['Heading 1'].font.size = Pt(14)
    document.styles['Heading 1'].paragraph_format.space_before = Pt(12)
    document.styles['Heading 1'].paragraph_format.space_after = Pt(3)
    document.add_paragraph(CONTENT['title'], 'Title')
    identity = document.add_paragraph('Shirsha Mitra   Student ID 2023521460130')
    identity.runs[0].font.size = Pt(11)
    intro = document.add_paragraph('Read the script paragraphs aloud. Rehearse with a timer to finish within three minutes, including pauses and animation clicks.')
    intro.runs[0].font.size = Pt(11)
    for item in CONTENT['slides']:
        if item['number'] == 4:
            document.add_page_break()
        document.add_paragraph(f"Slide {item['number']} {item['heading']}", 'Heading 1')
        timing = document.add_paragraph(f"Target {item['seconds']} seconds")
        timing.paragraph_format.space_after = Pt(5)
        timing.runs[0].font.size = Pt(11)
        document.add_paragraph(item['script'])
    document.core_properties.title = CONTENT['title']
    document.core_properties.subject = 'Ready to speak script for six thesis presentation slides'
    document.core_properties.author = 'Shirsha Mitra'
    document.core_properties.last_modified_by = 'Shirsha Mitra'
    target = OUT / 'Color_Constancy_Thesis_Progress_Speaking_Script_Expanded.docx'
    document.save(target)
    transcript = Document(target)
    text = '\n'.join(p.text for p in transcript.paragraphs)
    assert all(s['script'] in text for s in CONTENT['slides'])
    return str(target)


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    proof = build_pptx()
    proof['word_document'] = build_word()
    word_counts = [{'slide': s['number'], 'words': len(s['script'].split()), 'target_seconds': s['seconds']} for s in CONTENT['slides']]
    proof['word_counts'] = word_counts
    proof['total_script_words'] = sum(s['words'] for s in word_counts)
    proof['target_seconds'] = sum(s['seconds'] for s in CONTENT['slides'])
    transcript = ['READY TO SPEAK SCRIPT', 'Shirsha Mitra - Student ID 2023521460130',
                  'Six slides. Rehearse to finish within three minutes, including pauses and animation clicks.', '']
    for s in CONTENT['slides']:
        transcript += [f"Slide {s['number']} - {s['heading']} (target {s['seconds']} seconds)", s['script'], '']
    (OUT / 'Color_Constancy_Thesis_Progress_Script_Expanded.txt').write_text('\n'.join(transcript), encoding='utf-8')
    (BUILD / 'preservation_verification.json').write_text(json.dumps(proof, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
