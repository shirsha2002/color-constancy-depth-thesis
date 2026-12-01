"""Exactly 100 epochs, training/validation only; no test inference here."""
import argparse
import time
import numpy as np
import torch
from shared import *
from candidate import make,MODES


def score(net,ids,values):
    predictions=[];labels=[];net.eval()
    with torch.inference_mode():
        for start in range(0,len(ids),16):
            x,_,label=batch(ids[start:start+16],values)
            predictions.extend(net(torch.from_numpy(x).to('xpu'))['illuminant'].cpu().numpy().astype(float).tolist())
            labels.extend(label.astype(float).tolist())
    return float(angles(predictions,labels).mean())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=MODES,required=True)
    parser.add_argument('--fold',type=int,choices=range(3),required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();historical_check()
    frozen=json.loads((HOME/'frozen_run.json').read_text())
    assert all(sha(HOME/n)==h for n,h in frozen['sources_sha256'].items())
    assert not args.out.exists() and torch.xpu.is_available()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    seed=20261201+args.fold;torch.manual_seed(seed);torch.xpu.manual_seed_all(seed);np.random.seed(seed)
    manifest,values=load('ETH3D');membership=split(manifest,args.fold)
    net=make(args.mode).to('xpu');optimizer=torch.optim.Adam(net.parameters(),lr=.0003)
    config=dict(mode=args.mode,fold=args.fold,epochs=100,seed=seed,device='xpu',torch=str(torch.__version__),
                splits=membership,capacity=net.capacity(),batch_size=16,learning_rate=.0003,
                consistency=.1,damage_training=True,frozen_run_sha256=sha(HOME/'frozen_run.json'),outer_test_scored=False)
    args.out.mkdir(parents=True);write(args.out/'config.json',config)
    order=np.random.default_rng(seed);corrupt=np.random.default_rng(seed+1)
    history=[];best=float('inf');started=time.monotonic()
    for epoch in range(1,101):
        net.train();losses=[]
        ids=[membership['train'][i] for i in order.permutation(len(membership['train']))]
        for start in range(0,len(ids),16):
            x,bad,label=batch(ids[start:start+16],values,corrupt,True)
            a,b,y=[torch.from_numpy(v).to('xpu') for v in (x,bad,label)]
            optimizer.zero_grad(set_to_none=True)
            loss=objective(net(a),net(b),y,.1);assert torch.isfinite(loss)
            loss.backward();optimizer.step();losses.append(float(loss.detach()))
        validation=score(net,membership['validation'],values)
        history.append(dict(epoch=epoch,training_loss=float(np.mean(losses)),validation_mean_deg=validation))
        if validation<best:
            best=validation
            torch.save(dict(state_dict=net.state_dict(),epoch=epoch,config=config),args.out/'validation_selected.pt')
        if epoch%10==0:write(args.out/'history.json',history)
        if epoch%25==0:print(f'{args.mode}/fold{args.fold}: epoch {epoch}/100, validation {validation:.4f}',flush=True)
    torch.save(dict(state_dict=net.state_dict(),epoch=100,config=config),args.out/'fixed_final.pt')
    selected=torch.load(args.out/'validation_selected.pt',map_location='cpu',weights_only=True)
    write(args.out/'complete.json',dict(status='complete',epochs=100,wall_seconds=time.monotonic()-started,
          config_sha256=sha(args.out/'config.json'),validation_selected_epoch=selected['epoch'],
          checkpoints_sha256={n:sha(args.out/n) for n in ('fixed_final.pt','validation_selected.pt')},outer_test_scored=False))
    print(f'COMPLETE {args.mode}/fold{args.fold}; no test scoring',flush=True)


if __name__=='__main__':main()
