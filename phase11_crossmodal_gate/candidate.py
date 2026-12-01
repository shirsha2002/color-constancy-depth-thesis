"""Input-only RGB-neighborhood cues; candidate, not calibrated reliability."""
import torch
from torch import nn
from torch.nn import functional as F
from shared import legacy

MODES=('geometry','global_rgb','local_rgb')


def rgb_neighborhood_cues(xyz,rgb):
    valid=xyz[:,2:3].abs()>1e-8
    z=torch.where(valid,xyz[:,2:3],torch.ones_like(xyz[:,2:3]))
    rays=(xyz[:,:2]/z).transpose(1,2)
    distance=torch.cdist(rays,rays,compute_mode='donot_use_mm_for_euclid_dist')
    count=xyz.shape[-1];k=min(8,count-1)
    if k<1:raise ValueError('At least two points required')
    distance=distance.masked_fill(~valid.squeeze(1)[:,None,:],float('inf'))
    distance=distance.masked_fill(torch.eye(count,device=xyz.device,dtype=torch.bool)[None],float('inf'))
    cutoff=distance.topk(k,dim=-1,largest=False).values[:,:,-1:]
    support=torch.isfinite(distance)&(distance<=cutoff)&valid.squeeze(1)[:,:,None]
    positive=rgb.clamp_min(0)
    chromaticity=(positive/positive.sum(1,keepdim=True).clamp_min(1e-8)).transpose(1,2)
    difference=torch.cdist(chromaticity,chromaticity,compute_mode='donot_use_mm_for_euclid_dist')
    difference=torch.where(support,difference,torch.zeros_like(difference))
    denominator=support.sum(-1).clamp_min(1)
    mean=difference.sum(-1)/denominator
    rms=(difference.square().sum(-1)/denominator).sqrt()
    return torch.stack([mean,rms],dim=1),valid


class CrossModalGate(legacy.ReliabilityFusion):
    def __init__(self,kind):
        assert kind in ('global_rgb','local_rgb')
        super().__init__('learned')
        self.kind=kind
        previous=self.gate[0]
        expanded=nn.Conv1d(6,16,1)
        with torch.no_grad():
            expanded.weight[:,:4].copy_(previous.weight)
            expanded.weight[:,4:].zero_()
            expanded.bias.copy_(previous.bias)
        self.gate[0]=expanded

    def cues(self,cloud):
        xyz,rgb=cloud[:,:3].detach(),cloud[:,3:].detach()
        geometry,valid=legacy.reliability_cues(xyz)
        colors,_=rgb_neighborhood_cues(xyz,rgb)
        if self.kind=='global_rgb':
            average=(colors*valid).sum(-1,keepdim=True)/valid.sum(-1,keepdim=True).clamp_min(1)
            colors=average.expand_as(colors)*valid
        return torch.cat([geometry,colors],dim=1),valid

    def forward(self,cloud):
        if cloud.ndim!=3 or cloud.shape[1]!=6 or not torch.isfinite(cloud).all():
            raise ValueError('Expected finite B x 6 x N XYZRGB')
        xyz,rgb=cloud[:,:3],cloud[:,3:]
        cues,valid=self.cues(cloud)
        color=self.color(rgb)
        geometry=self.geometry(torch.where(valid,xyz,torch.zeros_like(xyz)))
        weight=valid.to(xyz.dtype)*torch.sigmoid(self.gate(cues))
        fused=color+weight*geometry
        context=torch.cat([fused.mean(-1,keepdim=True),fused.amax(-1,keepdim=True)],dim=1)
        local=F.softplus(self.head(torch.cat([fused,context.expand(-1,-1,fused.shape[-1])],dim=1)))+1e-6
        return dict(illuminant=local.mean(-1),gate=weight,local_illuminant=local)


def make(mode):
    assert mode in MODES
    return legacy.ReliabilityFusion('learned') if mode=='geometry' else CrossModalGate(mode)
