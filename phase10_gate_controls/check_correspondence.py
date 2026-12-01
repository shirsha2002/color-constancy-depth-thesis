"""Post-hoc train-only check of geometry-only gate correspondence blindness."""
import json
import numpy as np
import torch
from common import *


def main():
    legacy_check();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    manifest,values=load('ETH3D');rows=[]
    for fold in range(3):
        folder=P9/'runs/eth3d_pilot_v1/learned'/f'fold{fold}'
        done=json.loads((folder/'complete.json').read_text())
        assert sha(folder/'fixed_final.pt')==done['checkpoints_sha256']['fixed_final.pt']
        state=torch.load(folder/'fixed_final.pt',map_location='cpu',weights_only=True)
        net=make('learned').to('xpu');net.load_state_dict(state['state_dict']);net.eval()
        ids=split(manifest,fold)['train'][:16]
        arrays,_,_=batch(ids,values);x=torch.from_numpy(arrays).to('xpu')
        permutation=torch.from_numpy(np.random.default_rng(20261201+fold).permutation(256)).to('xpu')
        altered=x.clone();altered[:,:3]=x[:,:3,permutation]
        assert torch.equal(altered[:,3:],x[:,3:])
        with torch.inference_mode():
            clean=net(x);shuffled=net(altered)
        expected=clean['gate'][:,:,permutation]
        difference=float((expected-shuffled['gate']).abs().max())
        torch.testing.assert_close(expected,shuffled['gate'],atol=2e-6,rtol=0)
        rows.append(dict(fold=fold,subset='training',captures=len(ids),max_gate_difference=difference,
                         rgb_unchanged=True,geometry_set_unchanged=True,gate_follows_geometry_permutation=True))
    write(HOME/'correspondence_check.json',dict(status='PASS',post_hoc_diagnostic=True,
          outer_test_inference=False,source_sha256=sha(Path(__file__)),rows=rows,
          interpretation='A geometry-only gate is permutation-equivariant in XYZ even when RGB is held fixed. Its weights do not independently detect that XYZ has been assigned to the wrong RGB points. This is an input-information limitation, not proof of accuracy or calibrated reliability.'))
    print(json.dumps(rows,indent=2),flush=True)


if __name__=='__main__':main()
