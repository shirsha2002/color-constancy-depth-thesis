"""Restore empty notes in a copy of an existing PPTX, preserving its slides."""
from pathlib import Path
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile

P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
ET.register_namespace('p', P)
ET.register_namespace('a', A)
ET.register_namespace('r', R)
NS = {'p': P, 'a': A}


def paragraph(text, size, bold=False):
    element = ET.Element(f'{{{A}}}p')
    props = ET.SubElement(element, f'{{{A}}}pPr')
    spacing = ET.SubElement(props, f'{{{A}}}spcAft')
    ET.SubElement(spacing, f'{{{A}}}spcPts', {'val': '900'})
    font = ET.SubElement(props, f'{{{A}}}defRPr', {'sz': str(size), 'b': '1' if bold else '0'})
    fill = ET.SubElement(font, f'{{{A}}}solidFill')
    ET.SubElement(fill, f'{{{A}}}srgbClr', {'val': '000000'})
    ET.SubElement(font, f'{{{A}}}latin', {'typeface': 'Arial'})
    run = ET.SubElement(element, f'{{{A}}}r')
    ET.SubElement(run, f'{{{A}}}t').text = text
    return element


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--script', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    assert args.source.resolve() != args.output.resolve(), 'Use a separate output copy'
    assert not args.output.exists(), 'Refusing to replace an existing output'
    content = json.loads(args.script.read_text(encoding='utf-8'))
    source_hash = hashlib.sha256(args.source.read_bytes()).hexdigest()
    changed = {}
    with zipfile.ZipFile(args.source) as source:
        for slide in content['slides']:
            name = f"ppt/notesSlides/notesSlide{slide['number']}.xml"
            root = ET.fromstring(source.read(name))
            bodies = [shape.find('p:txBody', NS) for shape in root.findall('.//p:sp', NS)
                      if shape.find('p:nvSpPr/p:nvPr/p:ph', NS) is not None
                      and shape.find('p:nvSpPr/p:nvPr/p:ph', NS).get('type') == 'body']
            assert len(bodies) == 1 and bodies[0] is not None
            body = bodies[0]
            assert not ''.join(t.text or '' for t in body.findall('.//a:t', NS)).strip(), 'Existing notes are not empty'
            for old in list(body.findall('a:p', NS)):
                body.remove(old)
            body.append(paragraph(f"Slide {slide['number']} {slide['heading']} - target {slide['seconds']} seconds", 1400, True))
            body.append(paragraph(slide['script'], 1800))
            body.append(paragraph('Presenter cue - do not read aloud', 1400, True))
            body.append(paragraph(slide['cue'], 1400))
            changed[name] = ET.tostring(root, encoding='utf-8', xml_declaration=True)
        with zipfile.ZipFile(args.output, 'w', zipfile.ZIP_DEFLATED) as output:
            for info in source.infolist():
                output.writestr(info, changed.get(info.filename, source.read(info.filename)))
    with zipfile.ZipFile(args.source) as source, zipfile.ZipFile(args.output) as output:
        assert output.testzip() is None
        assert source.namelist() == output.namelist()
        for name in source.namelist():
            if name not in changed:
                assert source.read(name) == output.read(name)
        for slide in content['slides']:
            root = ET.fromstring(output.read(f"ppt/notesSlides/notesSlide{slide['number']}.xml"))
            text = '\n'.join(''.join(t.text or '' for t in p.findall('.//a:t', NS)) for p in root.findall('.//a:p', NS))
            assert slide['script'] in text
    assert hashlib.sha256(args.source.read_bytes()).hexdigest() == source_hash
    print(json.dumps({'notes_restored': len(changed), 'source_preserved': True,
                      'all_non_note_parts_byte_identical': True,
                      'output_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest()}, indent=2))


if __name__ == '__main__':
    main()
