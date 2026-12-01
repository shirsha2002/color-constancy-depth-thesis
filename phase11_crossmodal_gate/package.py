"""Bundle every new checkpoint and training record with exact file hashes."""
import zipfile
import hashlib
from shared import *


def main():
    assert json.loads((HOME/'independent_verification.json').read_text())['status']=='PASS'
    assert len(list((HOME/'runs').rglob('complete.json')))==9
    files=sorted(p for p in (HOME/'runs').rglob('*') if p.is_file() and p.suffix in ('.pt','.json'))
    assert len([p for p in files if p.suffix=='.pt'])==18
    records=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files]
    target=HOME/'artifacts/Phase11_Crossmodal_Gate_Models.zip';target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for r in records:z.write(ROOT/r['path'],r['path'])
        z.writestr('Checkpoint_File_Hashes.json',json.dumps(records,indent=2))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for r in records:assert hashlib.sha256(z.read(r['path'])).hexdigest()==r['sha256']
    write(HOME/'artifact_manifest.json',dict(models=9,checkpoints=18,training_files=len(files),
          archive=target.relative_to(ROOT).as_posix(),bytes=target.stat().st_size,sha256=sha(target),files=records))
    print(f'Packaged {len(files)} training files, 18 checkpoints; {target.stat().st_size/1048576:.2f} MiB',flush=True)


if __name__=='__main__':main()
