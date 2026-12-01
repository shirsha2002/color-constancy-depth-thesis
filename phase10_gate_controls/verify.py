"""Additional saved-state audit with independently implemented acos scoring."""
import json
import numpy as np
import torch
from common import *


def independently_score(pred, target):
    a=np.asarray(pred,dtype=np.float64);b=np.asarray(target,dtype=np.float64)
    cosine=np.einsum('ij,ij->i',a,b)/(np.sqrt(np.einsum('ij,ij->i',a,a))*np.sqrt(np.einsum('ij,ij->i',b,b)))
    return np.arccos(np.clip(cosine,-.999999,.999999))*180/np.pi


def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);legacy_check()
    frozen=json.loads((HOME/'frozen_run.json').read_text())
    assert all(sha(HOME/n)==v for n,v in frozen['source_sha256'].items())
    assert sha(HOME/'diagnostics.json')==frozen['diagnostics_sha256']
    manifest,values=load('ETH3D');rows=json.loads((HOME/'predictions.json').read_text())
    assert len(rows)==1950
    maximum=0.;checkpoints=0;fresh_clean_predictions=0;validation_checkpoints=0
    for mode,fold,epochs in [('constant',f,100) for f in range(3)]+[('learned',0,1000)]:
        folder=HOME/'runs'/f'{mode}_{epochs}'/f'fold{fold}'
        cfg=json.loads((folder/'config.json').read_text());done=json.loads((folder/'complete.json').read_text())
        history=json.loads((folder/'history.json').read_text())
        assert done['status']=='complete' and done['epochs']==epochs
        assert cfg['splits']==split(manifest,fold) and cfg['seed']==20261116+fold
        assert cfg['mode']==mode and cfg['epochs']==epochs and cfg['device']=='xpu'
        assert cfg['damage_training'] and cfg['consistency']==.1 and cfg['learning_rate']==.0003
        assert cfg['frozen_run_sha256']==sha(HOME/'frozen_run.json')
        assert sha(folder/'config.json')==done['config_sha256']
        assert [r['epoch'] for r in history]==list(range(1,epochs+1))
        assert np.isfinite([[r['training_loss'],r['validation_mean_deg']] for r in history]).all()
        best=int(np.argmin([r['validation_mean_deg'] for r in history]))+1
        assert best==done['validation_selected_epoch']
        for name,digest in done['checkpoints_sha256'].items():
            assert sha(folder/name)==digest
            state=torch.load(folder/name,map_location='cpu',weights_only=True)
            expected=100 if name=='epoch100.pt' else epochs if name=='fixed_final.pt' else best
            assert state['epoch']==expected and state['config']==cfg
            assert all(torch.isfinite(v).all() for v in state['state_dict'].values())
            net=make(mode).to('xpu');net.load_state_dict(state['state_dict']);net.eval()
            ids=cfg['splits']['validation'];predictions=[];labels=[]
            with torch.inference_mode():
                for start in range(0,len(ids),16):
                    x,_,label=batch(ids[start:start+16],values)
                    predictions.extend(net(torch.from_numpy(x).to('xpu'))['illuminant'].cpu().numpy().tolist())
                    labels.extend(label.tolist())
            error=abs(float(independently_score(predictions,labels).mean())-history[expected-1]['validation_mean_deg'])
            maximum=max(maximum,error);assert error<1e-8
            checkpoints+=1;validation_checkpoints+=1
            if mode=='constant':
                selection=name.removesuffix('.pt')
                ids=cfg['splits']['test'];predictions=[]
                with torch.inference_mode():
                    for start in range(0,len(ids),16):
                        x,_,_=batch(ids[start:start+16],values)
                        predictions.extend(net(torch.from_numpy(x).to('xpu'))['illuminant'].cpu().numpy().tolist())
                saved={r['id']:r for r in rows if r['fold']==fold and r['selection']==selection and r['condition']=='clean'}
                np.testing.assert_array_equal(predictions,[saved[sid]['prediction'] for sid in ids])
                fresh_clean_predictions+=len(ids)
            else:
                assert not list(folder.glob('*predictions*.json')) and not cfg['outer_test_inference']
            del net
    for selection in ('fixed_final','validation_selected'):
        for condition in DAMAGE:
            selected=[r for r in rows if r['selection']==selection and r['condition']==condition]
            assert len(selected)==len({r['id'] for r in selected})==195
            for r in selected:
                assert r['id'] in split(manifest,r['fold'])['test']
                np.testing.assert_array_equal(r['label'],values[r['id']][1].astype(float))
            recalculated=independently_score([r['prediction'] for r in selected],[r['label'] for r in selected])
            np.testing.assert_allclose(recalculated,[r['error_deg'] for r in selected],atol=1e-8,rtol=0)
    assert checkpoints==9 and fresh_clean_predictions==390
    write(HOME/'independent_verification.json',dict(status='PASS',checkpoints_loaded_and_validation_reinferred=checkpoints,
          constant_clean_test_predictions_reproduced_exactly=fresh_clean_predictions,
          new_test_prediction_angles_independently_recomputed=len(rows),
          max_validation_reinference_difference_deg=maximum,all_training_histories_and_selection_checked=True,
          no_longer_run_test_predictions=True,legacy_source_hashes_unchanged=True,
          verifier_sha256=sha(Path(__file__)),paid_compute=False))
    print('PASS: 9 checkpoints, 390 exact clean re-inferences, 1950 independent angle scores',flush=True)


if __name__=='__main__':main()
