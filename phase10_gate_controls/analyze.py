"""Audit new controls and report all declared comparisons without tuning."""
import json
import numpy as np
import torch
from common import *


def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    frozen=json.loads((HOME/'frozen_run.json').read_text());legacy_check()
    assert all(sha(HOME/n)==h for n,h in frozen['source_sha256'].items())
    assert sha(P9/'pilot_v1/predictions.json')==frozen['historical_predictions_sha256']
    assert sha(P9/'pilot_v1/audit.json')==frozen['historical_audit_sha256']
    assert sha(P9/'pilot_v1/evaluation_manifest.json')==frozen['historical_evaluation_manifest_sha256']
    assert json.loads((HOME/'execution.json').read_text())['status']=='COMPLETE'
    manifest,values=load('ETH3D')
    evaluation=json.loads((P9/'pilot_v1/evaluation_manifest.json').read_text())
    clouds={}
    for sample in evaluation['samples']:
        assert sha(ROOT/sample['cloud'])==sample['cloud_sha256']
        assert sha(ROOT/sample['label'])==sample['label_sha256']
        clouds[(sample['condition'],sample['id'])]=np.load(ROOT/sample['cloud']).astype(np.float32)
    rows=[];states=[]
    for fold in range(3):
        folder=HOME/'runs/constant_100'/f'fold{fold}'
        cfg=json.loads((folder/'config.json').read_text());completed=json.loads((folder/'complete.json').read_text())
        history=json.loads((folder/'history.json').read_text())
        assert cfg['splits']==split(manifest,fold)
        assert cfg['seed']==20261116+fold and cfg['epochs']==100 and cfg['mode']=='constant'
        assert cfg['frozen_run_sha256']==sha(HOME/'frozen_run.json')
        assert [r['epoch'] for r in history]==list(range(1,101))
        selected=int(np.argmin([r['validation_mean_deg'] for r in history]))+1
        assert selected==completed['validation_selected_epoch']
        assert sha(folder/'config.json')==completed['config_sha256']
        ids=cfg['splits']['test']; labels=np.stack([values[sid][1] for sid in ids])
        for selection in ('fixed_final','validation_selected'):
            name=selection+'.pt';assert sha(folder/name)==completed['checkpoints_sha256'][name]
            state=torch.load(folder/name,map_location='cpu',weights_only=True)
            assert state['config']==cfg and state['epoch']==(100 if selection=='fixed_final' else selected)
            net=make('constant').to('xpu');net.load_state_dict(state['state_dict']);net.eval()
            for condition in DAMAGE:
                predictions=[]
                with torch.inference_mode():
                    for start in range(0,len(ids),16):
                        x=np.stack([clouds[(condition,sid)].T.copy() for sid in ids[start:start+16]])
                        predictions.extend(net(torch.from_numpy(x).to('xpu'))['illuminant'].cpu().numpy().astype(float).tolist())
                errors=angles(predictions,labels)
                a=np.asarray(predictions);b=labels.astype(float)
                check=np.rad2deg(np.arccos(np.clip((a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)),-.999999,.999999)))
                np.testing.assert_allclose(errors,check,atol=1e-8,rtol=0)
                for sid,pred,label,error in zip(ids,predictions,labels.tolist(),errors):
                    rows.append(dict(method='constant',fold=fold,selection=selection,condition=condition,id=sid,
                                     prediction=pred,label=label,error_deg=float(error)))
            # Exact same-device save/load re-inference on a fixed clean batch.
            repeat=make('constant').to('xpu');repeat.load_state_dict(state['state_dict']);repeat.eval()
            x=torch.from_numpy(np.stack([clouds[('clean',sid)].T.copy() for sid in ids[:16]])).to('xpu')
            with torch.inference_mode(): assert torch.equal(net(x)['illuminant'],repeat(x)['illuminant'])
            states.append(dict(fold=fold,selection=selection,gate=float(torch.sigmoid(state['state_dict']['global_logit'])),epoch=state['epoch']))
    assert len(rows)==1950
    old=json.loads((P9/'pilot_v1/predictions.json').read_text())
    combined=old+rows;ids=[s['id'] for s in manifest['samples']]
    def errors(method,conditions):
        lookup={(r['id'],r['condition']):r['error_deg'] for r in combined if r['method']==method and r['selection']=='fixed_final'}
        return np.array([np.mean([lookup[sid,c] for c in conditions]) for sid in ids])
    summary=[]
    for selection in ('fixed_final','validation_selected'):
        for condition in DAMAGE:
            subset=[r['error_deg'] for r in rows if r['selection']==selection and r['condition']==condition]
            assert len(subset)==195
            summary.append(dict(method='constant',selection=selection,condition=condition,n=195,mean=float(np.mean(subset)),median=float(np.median(subset))))
    rng=np.random.default_rng(20261201);pairs=[]
    for method in ('learned','mask'):
        for endpoint,conditions in [('clean',['clean']),('average_damaged',DAMAGE[1:])]:
            delta=errors(method,conditions)-errors('constant',conditions)
            boot=delta[rng.integers(0,195,(10000,195))].mean(1)
            pairs.append(dict(contrast=method+' minus constant',endpoint=endpoint,mean_deg=float(delta.mean()),
                              conditional95=np.percentile(boot,[2.5,97.5]).tolist(),multiplicity_adjusted=False))
    folder=HOME/'runs/learned_1000/fold0'
    completed=json.loads((folder/'complete.json').read_text());cfg=json.loads((folder/'config.json').read_text())
    history=json.loads((folder/'history.json').read_text());previous=json.loads((P9/'runs/eth3d_pilot_v1/learned/fold0/history.json').read_text())
    assert cfg['mode']=='learned' and cfg['epochs']==1000 and not cfg['outer_test_inference']
    assert completed['status']=='complete' and len(history)==1000
    assert sha(folder/'config.json')==completed['config_sha256']
    for name,digest in completed['checkpoints_sha256'].items():assert sha(folder/name)==digest
    legacy=torch.load(P9/'runs/eth3d_pilot_v1/learned/fold0/fixed_final.pt',map_location='cpu',weights_only=True)
    checkpoint100=torch.load(folder/'epoch100.pt',map_location='cpu',weights_only=True)
    parity=all(torch.equal(v,checkpoint100['state_dict'][n]) for n,v in legacy['state_dict'].items())
    loss_gap=max(abs(a['training_loss']-b['training_loss']) for a,b in zip(history[:100],previous))
    validation_gap=max(abs(a['validation_mean_deg']-b['validation_mean_deg']) for a,b in zip(history[:100],previous))
    assert parity and loss_gap==0 and validation_gap<1e-8
    best=int(np.argmin([r['validation_mean_deg'] for r in history]))+1
    assert best==completed['validation_selected_epoch']
    feasibility=dict(fold=0,epochs=1000,validation_n=26,outer_test_scored=False,first100_weights_exactly_match_pilot=parity,
                     first100_max_training_loss_difference=loss_gap,first100_max_validation_difference=validation_gap,
                     epoch100_validation_deg=history[99]['validation_mean_deg'],epoch1000_validation_deg=history[-1]['validation_mean_deg'],
                     best_validation_epoch=best,best_validation_deg=history[best-1]['validation_mean_deg'],wall_seconds=completed['wall_seconds'])
    write(HOME/'predictions.json',rows);write(HOME/'summary.json',summary);write(HOME/'paired.json',pairs)
    write(HOME/'longer_feasibility.json',feasibility)
    write(HOME/'audit.json',dict(status='PASS',new_models=4,new_control_test_predictions=1950,
          constant_checkpoint_selections=states,checkpoint_hashes_verified=9,independent_acos_atan2_agreement=True,
          same_xpu_reload_predictions_exact=True,legacy_first100_epoch_weights_exact=True,
          legacy_source_hashes_unchanged=True,longer_run_outer_test_scored=False,paid_compute=False))
    print(json.dumps(dict(summary=summary,paired=pairs,longer_feasibility=feasibility),indent=2),flush=True)


if __name__=='__main__':main()
