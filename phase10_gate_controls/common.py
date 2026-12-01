"""Import immutable pilot code and add one explicitly declared control."""
from pathlib import Path
import json
import sys
import torch
from torch import nn
from torch.nn import functional as F

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
P9 = ROOT / 'phase9_reliability_fusion'
sys.path.insert(0, str(P9))
from data import load, split, batch, damage, DAMAGE, sha
from model import ReliabilityFusion, objective


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')


def legacy_check():
    cfg = json.loads((P9/'pilot_v1/frozen_run.json').read_text())
    assert all(sha(P9/name) == digest for name, digest in cfg['source_sha256'].items())
    assert sha(P9/'pilot_v1/evaluation_manifest.json') == cfg['evaluation_manifest_sha256']
    return cfg


class ConstantGate(ReliabilityFusion):
    """Shared branches/head, one learned scalar, no input reliability cues.

    Initialize the legacy modules first to keep shared weights identical at a
    given seed. Delete the unused 97-parameter cue MLP and add one zero logit.
    Active capacity is 96 parameters below learned gating, not exactly matched.
    """
    def __init__(self):
        super().__init__('learned')
        del self.gate
        self.global_logit = nn.Parameter(torch.zeros(()))
        self.mode = 'constant'

    def forward(self, cloud):
        if cloud.ndim != 3 or cloud.shape[1] != 6 or not torch.isfinite(cloud).all():
            raise ValueError('Expected finite B x 6 x N XYZRGB')
        xyz, rgb = cloud[:, :3], cloud[:, 3:]
        valid = xyz[:, 2:3].abs() > 1e-8
        geometry = self.geometry(torch.where(valid, xyz, torch.zeros_like(xyz)))
        color = self.color(rgb)
        weight = valid.to(xyz.dtype) * torch.sigmoid(self.global_logit)
        fused = color + weight * geometry
        context = torch.cat([fused.mean(-1, keepdim=True), fused.amax(-1, keepdim=True)], dim=1)
        local = F.softplus(self.head(torch.cat([fused, context.expand(-1,-1,fused.shape[-1])], dim=1))) + 1e-6
        return dict(illuminant=local.mean(-1), gate=weight, local_illuminant=local)

    def capacity(self):
        n = sum(p.numel() for p in self.parameters())
        return dict(allocated=n, active=n)


def make(mode):
    return ConstantGate() if mode == 'constant' else ReliabilityFusion(mode)


def angles(predictions, labels):
    import numpy as np
    a, b = np.asarray(predictions, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    theta = np.arctan2(np.linalg.norm(np.cross(a,b), axis=1), (a*b).sum(1))
    floor = np.arccos(.999999)
    return np.rad2deg(np.clip(theta, floor, np.pi-floor))
