"""Training-only implementation and timing checks before freezing the pilot."""
import io
import time
import numpy as np
import torch
from shared import *
from candidate import make,MODES


def main():
    historical_check();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    assert torch.xpu.is_available()
    manifest,values=load('ETH3D');ids=split(manifest,0)['train'][:16]
    clean,damaged,labels=batch(ids,values,np.random.default_rng(20261201),True)
    permutation=np.random.default_rng(20261202).permutation(256)
    x=torch.from_numpy(clean); altered=x.clone();altered[:,:3]=x[:,:3,permutation]
    capacities={};timings=[];cue_changes={}
    for seed in range(20261201,20261204):
        torch.manual_seed(seed);left=make('global_rgb')
        torch.manual_seed(seed);right=make('local_rgb')
        assert all(torch.equal(v,right.state_dict()[n]) for n,v in left.state_dict().items())
        with torch.no_grad():torch.testing.assert_close(left(x)['illuminant'],right(x)['illuminant'],atol=0,rtol=0)
    for mode in MODES:
        torch.manual_seed(20261201);cpu=make(mode)
        capacities[mode]=cpu.capacity()
        if mode!='geometry':
            with torch.no_grad():
                a,_=cpu.cues(x);b,_=cpu.cues(altered)
                cue_changes[mode]=float((a[:,4:]-b[:,4:]).abs().max())
                assert cue_changes[mode]>1e-6
        for device in ('cpu','xpu'):
            torch.manual_seed(20261201);net=make(mode).to(device)
            a,b,y=[torch.from_numpy(z).to(device) for z in (clean,damaged,labels)]
            with torch.no_grad():
                if device=='cpu':reference=net(a)['illuminant'].detach().cpu()
                else:torch.testing.assert_close(reference,net(a)['illuminant'].cpu(),atol=2e-5,rtol=2e-5)
            opt=torch.optim.Adam(net.parameters(),lr=.0003);durations=[]
            for step in range(8):
                if device=='xpu':torch.xpu.synchronize()
                started=time.monotonic();opt.zero_grad(set_to_none=True)
                loss=objective(net(a),net(b),y,.1);assert torch.isfinite(loss)
                loss.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
                if mode!='geometry':assert float(net.gate[0].weight.grad[:,4:].abs().sum())>0
                opt.step()
                if device=='xpu':torch.xpu.synchronize()
                if step>=2:durations.append(time.monotonic()-started)
            net.eval()
            with torch.no_grad():
                result=net(a)
                torch.testing.assert_close(result['illuminant'],net(a[:,:,permutation])['illuminant'],atol=2e-6,rtol=2e-5)
                torch.testing.assert_close(result['gate'][:,:,permutation],net(a[:,:,permutation])['gate'],atol=2e-6,rtol=2e-5)
                missing=a.clone();missing[:,:3]=0
                assert torch.count_nonzero(net(missing)['gate'])==0
                rgb=legacy.ReliabilityFusion('rgb').to(device)
                shared={n:v for n,v in net.state_dict().items() if not n.startswith('gate.')}
                rgb.load_state_dict(shared,strict=False)
                torch.testing.assert_close(net(missing)['illuminant'],rgb(missing)['illuminant'],atol=0,rtol=0)
                stream=io.BytesIO();torch.save(net.state_dict(),stream);stream.seek(0)
                duplicate=make(mode).to(device);duplicate.load_state_dict(torch.load(stream,map_location=device,weights_only=True))
                torch.testing.assert_close(result['illuminant'],duplicate(a)['illuminant'],atol=0,rtol=0)
            timings.append(dict(mode=mode,device=device,seconds_per_step=float(np.mean(durations))))
    assert capacities['local_rgb']==capacities['global_rgb']
    write(HOME/'checks.json',dict(status='PASS',training_only=True,outer_test_scored=False,
          capacities=capacities,timings=timings,rgb_cue_response_to_xyz_shuffle=cue_changes,
          tests=['shared_six_input_initialization','finite_cpu_xpu_predictions_gradients_updates',
                 'nonzero_extra_cue_gradients','permutation_after_updates','missing_geometry_fallback','exact_save_reload']))
    print(json.dumps(dict(status='PASS',capacities=capacities,timings=timings),indent=2),flush=True)


if __name__=='__main__':main()
