"""Supplementary training-only cue sensitivity; never select a model here."""
import torch
from shared import *
from candidate import rgb_neighborhood_cues


def main():
    historical_check();torch.set_num_threads(4)
    manifest,values=load('ETH3D');rows=[]
    for fold in range(3):
        ids=split(manifest,fold)['train'][:16]
        arrays,_,_=batch(ids,values);x=torch.from_numpy(arrays)
        base,mask=rgb_neighborhood_cues(x[:,:3],x[:,3:])
        for kind in ('rgb_gain_2','xyz_scale_2','xyz_scale_half'):
            xyz=x[:,:3].clone();rgb=x[:,3:].clone()
            if kind=='rgb_gain_2':rgb*=2
            else:xyz*=2 if kind=='xyz_scale_2' else .5
            result,changed=rgb_neighborhood_cues(xyz,rgb)
            same=mask&changed
            selected=same.expand_as(result)
            rows.append(dict(fold=fold,subset='training',transformation=kind,
                             validity_changed=int((mask!=changed).sum()),
                             mean_rgb_cue_abs_change=float((base-result).abs()[selected].mean()),
                             max_rgb_cue_abs_change=float((base-result).abs()[selected].max())))
    write(HOME/'numerical_checks.json',dict(status='RECORDED',post_hoc_diagnostic=True,
          outer_test_scored=False,source_sha256=sha(Path(__file__)),rows=rows,
          interpretation='Power-of-two coordinate/RGB scaling checks the new appearance-cue implementation on training inputs. This is not a general invariance guarantee or a model-accuracy result; arbitrary scaling and neighborhood ties may have different numerical behavior.'))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
