"""Package current presentation files together with the earlier research evidence."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/defense_2026_11_25'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    previous = json.loads((OUT / 'Public_File_Hashes.json').read_text())
    files = [ROOT / name for name in previous['files_sha256']]
    current = ROOT / 'output/arafat made pdf'
    files += [current / name for name in (
        'README.md',
        'Color_Constancy_Thesis_Progress_Expanded_Notes_Restored.pptx',
        'Color_Constancy_Thesis_Progress_Speaking_Script_Expanded.docx',
        'Color_Constancy_Thesis_Progress_Script_Expanded.txt',
        'Notes_Restoration_Verification.json')]
    files += sorted((current / 'slide_previews').glob('*.png'))
    files += [ROOT / 'output/research_downloads/CHECKPOINT_DOWNLOADS.json',
              ROOT / 'scripts/download_study_checkpoints.py']
    assert len(files) == len(set(files))
    assert all(p.is_file() for p in files)
    hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    manifest = {
        'prepared_date': '2026-11-29',
        'purpose': 'Current presentation, expanded speaker script and audited research evidence',
        'current_presentation_slides': 6,
        'expanded_script_words': 331,
        'notes_restored_in_separate_copy': True,
        'research_status': 'Completed development pilot; gating improvement not established',
        'files_sha256': hashes,
        'large_checkpoint_downloads': 'Use the existing public thesis-handoff-2026-11-24 release',
        'private_meeting_information_included': False
    }
    inventory = OUT / 'Latest_Public_File_Hashes_2026_11_29.json'
    inventory.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8', newline='\n')
    target = OUT / 'Thesis_Materials_Public_2026_11_29.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        for p in files + [inventory]:
            name = p.relative_to(ROOT).as_posix()
            assert '/private/' not in name and 'Defense_Pack_Private' not in name
            archive.write(p, name)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        for name, expected in hashes.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected
    print(json.dumps({'status': 'PASS', 'files': len(files) + 1, 'zip_bytes': target.stat().st_size,
                      'zip_mib': round(target.stat().st_size / 1048576, 2),
                      'sha256': sha(target)}, indent=2))


if __name__ == '__main__':
    main()
