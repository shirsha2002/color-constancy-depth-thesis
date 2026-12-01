"""Independent saved-state, selection and acos error verification."""
import numpy as np
import torch
from shared import *
from candidate import make,MODES


def score_vectors(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    cosine=np.einsum('ij,ij->i',a,b)/(np.sqrt(np.einsum('ij,ij->i',a,a))*np.sqrt(np.einsum('ij,ij->i',b,b)))
    return np.rad2deg(np.arccos(np.clip(cosine,-.999999,.999999)))


def predictions(net,ids,values):
    result=[]
    with torch.inference_mode():
        for start in range(0,len(ids),16):
            x,_,_=batch(ids[start:start+16],values)
            result.extend(net(torch.from_numpy(x).to('xpu'))['illuminant'].cpu().numpy().tolist())
    return result


def main():
    historical_check();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    frozen=json.loads((HOME/'frozen_run.json').read_text())
    assert all(sha(HOME/n)==h for n,h in frozen['sources_sha256'].items())
    assert sha(HOME/'checks.json')==frozen['checks_sha256']
    manifest,values=load('ETH3D');rows=json.loads((HOME/'predictions.json').read_text())
    assert len(rows)==5850
    checkpoints=0;clean_count=0;max_validation=0.
    for mode in MODES:
        for fold in range(3):
            folder=HOME/'runs'/mode/f'fold{fold}'
            cfg=json.loads((folder/'config.json').read_text());done=json.loads((folder/'complete.json').read_text())
            history=json.loads((folder/'history.json').read_text())
            assert cfg['splits']==split(manifest,fold) and cfg['mode']==mode and cfg['seed']==20261201+fold
            assert cfg['epochs']==100 and cfg['device']=='xpu' and cfg['learning_rate']==.0003
            assert cfg['batch_size']==16 and cfg['consistency']==.1 and cfg['damage_training']
            assert cfg['frozen_run_sha256']==sha(HOME/'frozen_run.json')
            assert done['status']=='complete' and sha(folder/'config.json')==done['config_sha256']
            assert [r['epoch'] for r in history]==list(range(1,101))
            assert np.isfinite([[r['training_loss'],r['validation_mean_deg']] for r in history]).all()
            best=int(np.argmin([r['validation_mean_deg'] for r in history]))+1
            assert best==done['validation_selected_epoch']
            for selection in ('fixed_final','validation_selected'):
                name=selection+'.pt';assert sha(folder/name)==done['checkpoints_sha256'][name]
                state=torch.load(folder/name,map_location='cpu',weights_only=True)
                epoch=100 if selection=='fixed_final' else best
                assert state['config']==cfg and state['epoch']==epoch
                net=make(mode).to('xpu');net.load_state_dict(state['state_dict']);net.eval()
                assert net.capacity()==cfg['capacity']
                ids=cfg['splits']['validation'];labels=[values[sid][1].tolist() for sid in ids]
                error=abs(float(score_vectors(predictions(net,ids,values),labels).mean())-history[epoch-1]['validation_mean_deg'])
                max_validation=max(max_validation,error);assert error<1e-8
                ids=cfg['splits']['test'];fresh=predictions(net,ids,values)
                saved={r['id']:r for r in rows if r['method']==mode and r['fold']==fold and r['selection']==selection and r['condition']=='clean'}
                np.testing.assert_array_equal(fresh,[saved[sid]['prediction'] for sid in ids])
                clean_count+=len(ids);checkpoints+=1;del net
    for mode in MODES:
        for selection in ('fixed_final','validation_selected'):
            for condition in DAMAGE:
                selected=[r for r in rows if r['method']==mode and r['selection']==selection and r['condition']==condition]
                assert len(selected)==len({r['id'] for r in selected})==195
                for r in selected:
                    assert r['id'] in split(manifest,r['fold'])['test']
                    np.testing.assert_array_equal(r['label'],values[r['id']][1].astype(float))
                recomputed=score_vectors([r['prediction'] for r in selected],[r['label'] for r in selected])
                np.testing.assert_allclose(recomputed,[r['error_deg'] for r in selected],atol=1e-8,rtol=0)
    assert checkpoints==18 and clean_count==1170
    write(HOME/'independent_verification.json',dict(status='PASS',new_models=9,checkpoint_states_loaded=checkpoints,
          validation_selection_and_histories_verified=True,max_validation_reinference_difference_deg=max_validation,
          clean_test_predictions_reproduced_exactly=clean_count,test_errors_independently_recomputed=len(rows),
          frozen_new_and_historical_sources_unchanged=True,verifier_sha256=sha(Path(__file__)),paid_compute=False))
    print('PASS: 18 checkpoints, 1170 exact clean predictions, 5850 independently recomputed errors',flush=True)


if __name__=='__main__':main()
