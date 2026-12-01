"""Evaluate all locked conditions only after all nine jobs complete."""
import numpy as np
import torch
from shared import *
from candidate import make,MODES


def infer(net,ids,arrays):
    predictions=[];net.eval()
    with torch.inference_mode():
        for start in range(0,len(ids),16):
            x=np.stack([arrays[sid].T.copy() for sid in ids[start:start+16]])
            predictions.extend(net(torch.from_numpy(x).to('xpu'))['illuminant'].cpu().numpy().astype(float).tolist())
    return predictions


def main():
    historical_check();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    frozen=json.loads((HOME/'frozen_run.json').read_text())
    assert all(sha(HOME/n)==h for n,h in frozen['sources_sha256'].items())
    assert sha(HOME/'checks.json')==frozen['checks_sha256']
    assert json.loads((HOME/'execution.json').read_text())['status']=='COMPLETE'
    assert sha(P9/'pilot_v1/evaluation_manifest.json')==frozen['historical_evaluation_sha256']
    manifest,values=load('ETH3D')
    assert sha(ROOT/data.MANIFESTS['ETH3D'])==frozen['source_manifest_sha256']
    evaluation=json.loads((P9/'pilot_v1/evaluation_manifest.json').read_text());arrays={c:{} for c in DAMAGE}
    for r in evaluation['samples']:
        assert sha(ROOT/r['cloud'])==r['cloud_sha256'] and sha(ROOT/r['label'])==r['label_sha256']
        arrays[r['condition']][r['id']]=np.load(ROOT/r['cloud']).astype(np.float32)
    rows=[];gate_response=[]
    for mode in MODES:
        for fold in range(3):
            folder=HOME/'runs'/mode/f'fold{fold}'
            cfg=json.loads((folder/'config.json').read_text());done=json.loads((folder/'complete.json').read_text())
            history=json.loads((folder/'history.json').read_text())
            assert done['status']=='complete' and cfg['splits']==split(manifest,fold)
            assert cfg['mode']==mode and cfg['seed']==20261201+fold and cfg['epochs']==100
            assert cfg['frozen_run_sha256']==sha(HOME/'frozen_run.json') and sha(folder/'config.json')==done['config_sha256']
            assert [r['epoch'] for r in history]==list(range(1,101))
            best=int(np.argmin([r['validation_mean_deg'] for r in history]))+1
            assert best==done['validation_selected_epoch']
            ids=cfg['splits']['test'];labels=[values[sid][1].astype(float).tolist() for sid in ids]
            for selection in ('fixed_final','validation_selected'):
                name=selection+'.pt';assert sha(folder/name)==done['checkpoints_sha256'][name]
                state=torch.load(folder/name,map_location='cpu',weights_only=True)
                assert state['config']==cfg and state['epoch']==(100 if selection=='fixed_final' else best)
                assert all(torch.isfinite(v).all() for v in state['state_dict'].values())
                net=make(mode).to('xpu');net.load_state_dict(state['state_dict']);net.eval()
                for condition in DAMAGE:
                    predictions=infer(net,ids,arrays[condition]);errors=angles(predictions,labels)
                    for sid,pred,label,error in zip(ids,predictions,labels,errors):
                        rows.append(dict(method=mode,fold=fold,selection=selection,condition=condition,id=sid,
                                         prediction=pred,label=label,error_deg=float(error)))
                if selection=='fixed_final':
                    chosen=cfg['splits']['validation'][:16]
                    x=torch.from_numpy(np.stack([values[sid][0].T.copy() for sid in chosen])).to('xpu')
                    permutation=torch.from_numpy(np.random.default_rng(20261202+fold).permutation(256)).to('xpu')
                    bad=x.clone();bad[:,:3]=x[:,:3,permutation]
                    with torch.inference_mode():
                        old=net(x)['gate'][:,:,permutation];new=net(bad)['gate']
                    gate_response.append(dict(mode=mode,fold=fold,subset='inner_validation',
                         mean_gate_response=float((old-new).abs().mean()),max_gate_response=float((old-new).abs().max())))
                del net
            print(f'Audited {mode}/fold{fold}',flush=True)
    assert len(rows)==5850
    summary=[];per_fold=[]
    for mode in MODES:
        for selection in ('fixed_final','validation_selected'):
            for condition in DAMAGE:
                chosen=[r for r in rows if r['method']==mode and r['selection']==selection and r['condition']==condition]
                assert len(chosen)==len({r['id'] for r in chosen})==195
                e=np.sort([r['error_deg'] for r in chosen])
                summary.append(dict(method=mode,selection=selection,condition=condition,n=195,
                                    mean=float(e.mean()),median=float(np.median(e)),worst25=float(e[-48:].mean())))
                for fold in range(3):
                    selected=[r['error_deg'] for r in chosen if r['fold']==fold];assert len(selected)==65
                    per_fold.append(dict(method=mode,selection=selection,condition=condition,fold=fold,n=65,mean=float(np.mean(selected))))
    ids=[r['id'] for r in manifest['samples']]
    def endpoint(mode,conditions):
        table={(r['id'],r['condition']):r['error_deg'] for r in rows if r['method']==mode and r['selection']=='fixed_final'}
        return np.array([np.mean([table[sid,c] for c in conditions]) for sid in ids])
    pairs=[];rng=np.random.default_rng(20261202)
    for a,b in [('local_rgb','global_rgb'),('local_rgb','geometry'),('global_rgb','geometry')]:
        for name,conditions in [('clean',['clean']),('average_damaged',DAMAGE[1:])]:
            delta=endpoint(a,conditions)-endpoint(b,conditions)
            bootstrap=delta[rng.integers(0,195,(10000,195))].mean(1)
            pairs.append(dict(contrast=a+' minus '+b,endpoint=name,role='primary' if b=='global_rgb' else 'secondary',
                              mean_deg=float(delta.mean()),conditional95=np.percentile(bootstrap,[2.5,97.5]).tolist(),multiplicity_adjusted=False))
    for name,value in [('predictions',rows),('summary',summary),('per_fold',per_fold),('paired',pairs),('gate_response',gate_response)]:
        write(HOME/(name+'.json'),value)
    write(HOME/'audit.json',dict(status='PASS',models=9,checkpoints_loaded=18,test_prediction_rows=5850,
          historical_sources_unchanged=True,all_histories_and_validation_selection_verified=True,
          analyzer_sha256=sha(Path(__file__)),paid_compute=False))
    print(json.dumps(dict(primary_contrasts=[p for p in pairs if p['role']=='primary'],summary=summary),indent=2),flush=True)


if __name__=='__main__':main()
