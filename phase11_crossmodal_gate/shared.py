"""Use frozen historical data and model code without editing those studies."""
from pathlib import Path
import importlib.util
import json
import numpy as np

HOME=Path(__file__).resolve().parent
ROOT=HOME.parent
P9=ROOT/'phase9_reliability_fusion'


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


data=module('phase11_frozen_data',P9/'data.py')
legacy=module('phase11_frozen_model',P9/'model.py')
load,split,batch,sha=data.load,data.split,data.batch,data.sha
DAMAGE=data.DAMAGE
objective=legacy.objective


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    temporary.replace(path)


def historical_check():
    for folder in (P9,ROOT/'phase10_gate_controls'):
        frozen=folder/'pilot_v1/frozen_run.json' if folder==P9 else folder/'frozen_run.json'
        config=json.loads(frozen.read_text())
        assert all(sha(folder/name)==h for name,h in config['source_sha256'].items())


def angles(prediction,label):
    a=np.asarray(prediction,dtype=np.float64);b=np.asarray(label,dtype=np.float64)
    a=a/np.linalg.norm(a,axis=1,keepdims=True);b=b/np.linalg.norm(b,axis=1,keepdims=True)
    floor=np.arccos(.999999)
    return np.rad2deg(np.clip(np.arctan2(np.linalg.norm(np.cross(a,b),axis=1),(a*b).sum(1)),floor,np.pi-floor))
