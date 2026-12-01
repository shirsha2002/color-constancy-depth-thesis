"""Freeze and run nine bounded serial local-GPU jobs."""
import os
import time
import subprocess
from shared import *
from candidate import MODES


def main():
    historical_check()
    checks=json.loads((HOME/'checks.json').read_text());assert checks['status']=='PASS'
    assert not (HOME/'frozen_run.json').exists(), 'Already frozen; do not retry silently'
    manifest,values=load('ETH3D')
    sources=['shared.py','candidate.py','checks.py','train.py','run.py','analyze.py','PROTOCOL.md','LITERATURE.md']
    write(HOME/'frozen_run.json',dict(date='2026-12-01',models=9,modes=list(MODES),epochs=100,
          seed_rule='20261201+fold',device='xpu',suite_timeout_seconds=2700,per_model_timeout_seconds=900,
          sources_sha256={n:sha(HOME/n) for n in sources},checks_sha256=sha(HOME/'checks.json'),
          source_manifest_sha256=sha(ROOT/data.MANIFESTS['ETH3D']),
          historical_evaluation_sha256=sha(P9/'pilot_v1/evaluation_manifest.json'),
          paid_compute=False,previous_benchmark_exposure=True))
    started=time.monotonic();executable=ROOT/'.venv-xpu/Scripts/python.exe'
    for fold in range(3):
        for mode in MODES:
            remaining=2700-(time.monotonic()-started)
            if remaining<=0:raise TimeoutError('Suite time limit')
            folder=HOME/'runs'/mode/f'fold{fold}'
            assert not folder.exists()
            command=[str(executable),str(HOME/'train.py'),'--mode',mode,'--fold',str(fold),'--out',str(folder)]
            print(f'START {mode}/fold{fold} on local Intel XPU',flush=True)
            worker=subprocess.Popen(command,cwd=ROOT,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0)
            try:code=worker.wait(timeout=min(900,remaining))
            except BaseException:
                if os.name=='nt':subprocess.run(['taskkill','/PID',str(worker.pid),'/T','/F'],capture_output=True)
                else:worker.kill()
                raise
            if code:raise RuntimeError(f'Worker failed {code}; stopped without retry')
    write(HOME/'execution.json',dict(status='COMPLETE',trained_models=9,wall_seconds=time.monotonic()-started,
                                   paid_compute=False,external_server_touched=False))
    print('All nine training jobs complete; evaluation is next.',flush=True)


if __name__=='__main__':main()
