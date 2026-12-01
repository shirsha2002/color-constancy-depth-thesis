"""Training/validation-only diagnosis and implementation/timing checks."""
import io
import json
import time
import numpy as np
import torch
from common import *
from model import reliability_cues


def stats(x):
    x = np.asarray(x, dtype=float)
    return dict(n=int(x.size), mean=float(x.mean()), std=float(x.std()),
                quantiles=np.quantile(x,[0,.05,.25,.5,.75,.95,1]).tolist(),
                below_005=float((x < .05).mean()), above_095=float((x > .95).mean()))


def main():
    legacy_check()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    assert torch.xpu.is_available()
    manifest, values = load('ETH3D')
    members = split(manifest,0)
    clean, damaged, labels = batch(members['train'][:16], values, np.random.default_rng(20261201), True)
    checks = {}
    for seed in (20261116,20261117,20261118):
        torch.manual_seed(seed); original = make('learned')
        torch.manual_seed(seed); constant = make('constant')
        for name, tensor in constant.state_dict().items():
            if name != 'global_logit': assert torch.equal(tensor, original.state_dict()[name])
    torch.manual_seed(20261116); net = make('constant')
    x = torch.from_numpy(clean)
    net.eval()
    with torch.no_grad():
        y = net(x)
        permutation = torch.randperm(256)
        torch.testing.assert_close(y['illuminant'], net(x[:,:,permutation])['illuminant'], atol=1e-6,rtol=1e-5)
        valid = x[:,2:3].abs()>1e-8
        assert torch.all(y['gate'][valid] == .5)
        missing = x.clone(); missing[:,:3]=0
        torch.manual_seed(20261116); rgb = make('rgb')
        torch.testing.assert_close(net(missing)['illuminant'], rgb(missing)['illuminant'],atol=0,rtol=0)
        stream=io.BytesIO();torch.save(net.state_dict(),stream);stream.seek(0)
        restored=make('constant');restored.load_state_dict(torch.load(stream,weights_only=True))
        torch.testing.assert_close(y['illuminant'],restored(x)['illuminant'],atol=0,rtol=0)
    measurements=[]
    for device in ('cpu','xpu'):
        for mode in ('constant','learned'):
            torch.manual_seed(20261116)
            candidate=make(mode).to(device)
            a,b,l=[torch.from_numpy(v).to(device) for v in (clean,damaged,labels)]
            optimizer=torch.optim.Adam(candidate.parameters(),lr=.0003)
            durations=[]; gradient=None
            for step in range(12):
                if device=='xpu': torch.xpu.synchronize()
                start=time.monotonic();optimizer.zero_grad(set_to_none=True)
                loss=objective(candidate(a),candidate(b),l,.1)
                assert torch.isfinite(loss)
                loss.backward()
                if mode=='constant':
                    gradient=float(candidate.global_logit.grad)
                    assert np.isfinite(gradient) and abs(gradient)>0
                optimizer.step()
                if device=='xpu': torch.xpu.synchronize()
                if step>=2: durations.append(time.monotonic()-start)
            if mode=='constant': assert float(candidate.global_logit.detach()) != 0
            measurements.append(dict(device=device,mode=mode,seconds_per_step=float(np.mean(durations)),capacity=candidate.capacity()))
            del candidate,optimizer
    rows=[];curve_rows=[]
    for fold in range(3):
        folder=P9/'runs/eth3d_pilot_v1/learned'/f'fold{fold}'
        completed=json.loads((folder/'complete.json').read_text())
        assert sha(folder/'fixed_final.pt')==completed['checkpoints_sha256']['fixed_final.pt']
        state=torch.load(folder/'fixed_final.pt',map_location='cpu',weights_only=True)
        net=make('learned').to('xpu');net.load_state_dict(state['state_dict']);net.eval()
        for mode in ('learned','mask','ordinary'):
            history=json.loads((P9/f'runs/eth3d_pilot_v1/{mode}/fold{fold}/history.json').read_text())
            v=np.array([h['validation_mean_deg'] for h in history])
            curve_rows.append(dict(mode=mode,fold=fold,best_epoch=int(v.argmin()+1),best_validation_deg=float(v.min()),
                                   final_validation_deg=float(v[-1]),first20_validation_mean=float(v[:20].mean()),last20_validation_mean=float(v[-20:].mean())))
        membership=split(manifest,fold)
        for subset in ('train','validation'):
            ids=membership[subset]
            assert not set(ids)&set(membership['test'])
            for condition in DAMAGE:
                gates=[];cues=[];ratios=[]
                rng=np.random.default_rng(20261201+fold)
                with torch.inference_mode():
                    for start in range(0,len(ids),16):
                        selected=ids[start:start+16]
                        arrays=[damage(values[sid][0],condition,rng).T.copy() for sid in selected]
                        x=torch.from_numpy(np.stack(arrays)).to('xpu')
                        result=net(x); features,valid=reliability_cues(x[:,:3])
                        mask=valid.cpu().numpy().reshape(-1)
                        gates.extend(result['gate'].cpu().numpy().reshape(-1)[mask].tolist())
                        cues.extend(features[:,2:3].cpu().numpy().reshape(-1)[mask].tolist())
                        color=net.color(x[:,3:]);geometry=net.geometry(torch.where(valid,x[:,:3],torch.zeros_like(x[:,:3])))
                        ratio=(result['gate']*geometry).norm(dim=1)/color.norm(dim=1).clamp_min(1e-12)
                        ratios.extend(ratio.cpu().numpy().reshape(-1)[mask].tolist())
                g=np.asarray(gates);c=np.asarray(cues)
                correlation=float(np.corrcoef(g,c)[0,1]) if g.std()>1e-12 and c.std()>1e-12 else None
                rows.append(dict(fold=fold,subset=subset,condition=condition,valid_point_gate=stats(g),
                                 gate_disagreement_pearson=correlation,weighted_geometry_to_color_norm_median=float(np.median(ratios))))
        del net
    write(HOME/'diagnostics.json',dict(status='PASS',outer_test_inference=False,device='xpu',
          implementation_checks=['shared_initialization_three_seeds','finite_nonzero_scalar_gradients_and_updates_cpu_xpu',
             'all_missing_same_weight_rgb_fallback','point_permutation','exact_save_reload'],
          measurements=measurements,gate_rows=rows,validation_curves=curve_rows,
          caveats=['Cues are not true reliability labels','Diagnostic damage is synthetic','No test-based model tuning']))
    print(json.dumps(dict(status='PASS',gate_rows=len(rows),measurements=measurements),indent=2),flush=True)


if __name__=='__main__':main()
