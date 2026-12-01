"""Archive every new checkpoint and training record, without copying datasets."""
from pathlib import Path
import hashlib
import json
import zipfile
from common import ROOT, HOME, sha, write


def main():
    assert json.loads((HOME/'independent_verification.json').read_text())['status']=='PASS'
    completed=list((HOME/'runs').rglob('complete.json'));assert len(completed)==4
    files=sorted(p for p in (HOME/'runs').rglob('*') if p.is_file() and p.suffix in ('.pt','.json'))
    assert len([p for p in files if p.suffix=='.pt'])==9
    records=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files]
    artifact=HOME/'artifacts/Phase10_Control_Feasibility_Models.zip'
    artifact.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(artifact,'w',zipfile.ZIP_DEFLATED) as archive:
        for record in records:archive.write(ROOT/record['path'],record['path'])
        archive.writestr('Checkpoint_File_Hashes.json',json.dumps(records,indent=2))
    with zipfile.ZipFile(artifact) as archive:
        assert archive.testzip() is None
        for record in records:assert hashlib.sha256(archive.read(record['path'])).hexdigest()==record['sha256']
    result=dict(models=4,checkpoints=9,training_files=len(records),archive=artifact.relative_to(ROOT).as_posix(),
                bytes=artifact.stat().st_size,sha256=sha(artifact),files=records)
    write(HOME/'artifact_manifest.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))


if __name__=='__main__':main()
