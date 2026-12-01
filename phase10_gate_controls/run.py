"""Freeze and execute a four-model, serial, bounded local-GPU study."""
import json
import subprocess
import time
import os
from common import *


def main():
    legacy_check()
    diagnostics=json.loads((HOME/'diagnostics.json').read_text())
    assert diagnostics['status']=='PASS'
    assert not (HOME/'frozen_run.json').exists(), 'Run is already frozen; inspect status instead of rerunning'
    sources=['common.py','diagnose.py','train.py','run.py','analyze.py','PROTOCOL.md']
    write(HOME/'frozen_run.json',dict(date='2026-12-01',models=4,device='xpu',paid_compute=False,
          source_sha256={n:sha(HOME/n) for n in sources},diagnostics_sha256=sha(HOME/'diagnostics.json'),
          historical_predictions_sha256=sha(P9/'pilot_v1/predictions.json'),
          historical_audit_sha256=sha(P9/'pilot_v1/audit.json'),
          historical_evaluation_manifest_sha256=sha(P9/'pilot_v1/evaluation_manifest.json'),
          constant_epochs=100,feasibility_epochs=1000,suite_timeout_seconds=3000))
    executable=ROOT/'.venv-xpu/Scripts/python.exe';started=time.monotonic()
    jobs=[('constant',f,100,900) for f in range(3)]+[('learned',0,1000,1800)]
    for mode,fold,epochs,limit in jobs:
        folder=HOME/'runs'/f'{mode}_{epochs}'/f'fold{fold}'
        remaining=3000-(time.monotonic()-started)
        if remaining<=0:raise TimeoutError('Suite limit reached')
        command=[str(executable),str(HOME/'train.py'),'--mode',mode,'--fold',str(fold),'--epochs',str(epochs),'--out',str(folder)]
        print(f'START {mode}/fold{fold}/{epochs} epochs on Intel XPU',flush=True)
        worker=subprocess.Popen(command,cwd=ROOT,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0)
        try:
            code=worker.wait(timeout=min(limit,remaining))
        except BaseException:
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(worker.pid),'/T','/F'],capture_output=True)
            else:worker.kill()
            raise
        if code:raise RuntimeError(f'Worker failed with exit code {code}; no retry')
    write(HOME/'execution.json',dict(status='COMPLETE',trained_models=4,paid_compute=False,
          wall_seconds=time.monotonic()-started,external_server_touched=False))
    print('All four jobs complete. Independent analysis is next.',flush=True)


if __name__=='__main__':main()
