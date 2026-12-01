"""Train the declared local control/feasibility jobs; never score outer tests."""
import argparse
import json
import time
import numpy as np
import torch
from common import *


def score(net, ids, values):
    result=[]; labels=[]
    net.eval()
    with torch.inference_mode():
        for start in range(0,len(ids),16):
            x,_,y=batch(ids[start:start+16],values)
            result.extend(net(torch.from_numpy(x).to('xpu'))['illuminant'].cpu().numpy().astype(float).tolist())
            labels.extend(y.astype(float).tolist())
    return float(angles(result,labels).mean())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=('constant','learned'),required=True)
    parser.add_argument('--fold',type=int,choices=range(3),required=True)
    parser.add_argument('--epochs',type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    assert (args.mode=='constant' and args.epochs==100) or (args.mode=='learned' and args.fold==0 and args.epochs==1000)
    frozen=json.loads((HOME/'frozen_run.json').read_text())
    assert all(sha(HOME/n)==h for n,h in frozen['source_sha256'].items())
    legacy_check()
    assert not args.out.exists(), 'Refusing to overwrite a run'
    assert torch.xpu.is_available()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    seed=20261116+args.fold
    torch.manual_seed(seed);torch.xpu.manual_seed_all(seed);np.random.seed(seed)
    manifest,values=load('ETH3D');membership=split(manifest,args.fold)
    net=make(args.mode).to('xpu')
    optimizer=torch.optim.Adam(net.parameters(),lr=.0003)
    configuration=dict(mode=args.mode,fold=args.fold,epochs=args.epochs,seed=seed,device='xpu',
                       torch=str(torch.__version__),batch_size=16,learning_rate=.0003,consistency=.1,
                       damage_training=True,capacity=net.capacity(),splits=membership,
                       frozen_run_sha256=sha(HOME/'frozen_run.json'),outer_test_inference=False)
    args.out.mkdir(parents=True);write(args.out/'config.json',configuration)
    order_rng=np.random.default_rng(seed);damage_rng=np.random.default_rng(seed+1)
    history=[];best=float('inf');started=time.monotonic()
    for epoch in range(1,args.epochs+1):
        net.train();losses=[]
        ids=[membership['train'][i] for i in order_rng.permutation(len(membership['train']))]
        for start in range(0,len(ids),16):
            clean,damaged,labels=batch(ids[start:start+16],values,damage_rng,True)
            a,b,y=[torch.from_numpy(v).to('xpu') for v in (clean,damaged,labels)]
            optimizer.zero_grad(set_to_none=True)
            loss=objective(net(a),net(b),y,.1)
            assert torch.isfinite(loss)
            loss.backward();optimizer.step();losses.append(float(loss.detach()))
        validation=score(net,membership['validation'],values)
        row=dict(epoch=epoch,training_loss=float(np.mean(losses)),validation_mean_deg=validation)
        if args.mode=='constant':row['valid_point_gate']=float(torch.sigmoid(net.global_logit.detach()))
        history.append(row)
        if validation<best:
            best=validation
            torch.save(dict(state_dict=net.state_dict(),epoch=epoch,config=configuration),args.out/'validation_selected.pt')
        if args.mode=='learned' and epoch==100:
            torch.save(dict(state_dict=net.state_dict(),epoch=epoch,config=configuration),args.out/'epoch100.pt')
            old=torch.load(P9/'runs/eth3d_pilot_v1/learned/fold0/fixed_final.pt',map_location='cpu',weights_only=True)
            assert all(torch.equal(v,net.state_dict()[name].cpu()) for name,v in old['state_dict'].items()), 'First 100 epochs differ from frozen pilot; stopping before longer training'
            previous=json.loads((P9/'runs/eth3d_pilot_v1/learned/fold0/history.json').read_text())
            assert all(a['training_loss']==b['training_loss'] for a,b in zip(history,previous))
            assert max(abs(a['validation_mean_deg']-b['validation_mean_deg']) for a,b in zip(history,previous))<1e-8
            write(args.out/'first100_parity.json',dict(status='PASS',weights_exact=True,training_losses_exact=True))
        if epoch%10==0 or epoch==args.epochs:
            write(args.out/'history.json',history)
        if epoch%100==0:
            print(f'{args.mode}/fold{args.fold}: {epoch}/{args.epochs}, validation {validation:.4f} deg',flush=True)
    torch.save(dict(state_dict=net.state_dict(),epoch=args.epochs,config=configuration),args.out/'fixed_final.pt')
    best_state=torch.load(args.out/'validation_selected.pt',map_location='cpu',weights_only=True)
    names=['fixed_final.pt','validation_selected.pt']+(['epoch100.pt'] if args.mode=='learned' else [])
    write(args.out/'complete.json',dict(status='complete',epochs=args.epochs,validation_selected_epoch=best_state['epoch'],
         config_sha256=sha(args.out/'config.json'),checkpoints_sha256={n:sha(args.out/n) for n in names},
         wall_seconds=time.monotonic()-started,outer_test_inference=False))
    print(f'COMPLETE {args.mode}/fold{args.fold}; no outer-test inference',flush=True)


if __name__=='__main__':main()
