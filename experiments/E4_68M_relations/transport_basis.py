"""M8b. A current measurement defines competing backward material paths.

Use public geometry to query earlier DiT slots separately for each hypothesis.
The model predicts support for each path. The same fitted weighting can be
integrated before or after the nonlinear candidate-action sweep.
"""
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68F_relations.score import check
from . import ray_motion as ray
from .material_model import RADIUS, clearance, concern

PATHS = ('static', *ray.METHODS)
TRAINED = ('transport', 'geometry', 'misplaced', 'same', 'noaction')
ARMS = (*TRAINED, 'collapsed', 'uniform', 'static', 'redirect')
TIMES = (24, 36)


class Bank(NamedTuple):
    local: torch.Tensor       # history, site, hypothesis, features
    address: torch.Tensor     # history, site, hypothesis, slot
    visible: torch.Tensor     # public sensor return at that address, not proof of visibility
    motion: torch.Tensor      # history, site, hypothesis, stamp, xyz
    available: torch.Tensor   # history, site, hypothesis
    valid: torch.Tensor       # history, site
    gap: torch.Tensor         # history, action, site, hypothesis
    xyz: torch.Tensor
    plane: torch.Tensor
    action: torch.Tensor

    def batch(self, rows):
        return Bank(*(a[rows] for a in self))


def queries(point, k, depth):
    """Project a hypothetical old point, keep censored locations separate."""
    b = len(point)
    projection = np.einsum('bij,b...j->b...i', k, point)
    z = projection[..., 2]
    uv = projection[..., :2]/np.where(z > 0.,z,1.)[..., None]
    inside = (z > 0.) & ((uv >= 0.) & (uv < (624.,360.))).all(-1)
    x, y = np.moveaxis(np.floor(np.where(inside[...,None],uv,0.)/12.).astype(np.int64),-1,0)
    address = y*52+x
    prior = depth[np.arange(b)[:,None,None], address]
    known = inside & (prior > 0.)
    error = np.where(known, prior-z, 0.)
    return address, known, inside, error


def build(public, device):
    v = ray.estimate(public)
    n = len(v.valid)
    depth = public['z'].reshape(n,49,-1).astype(float)
    k = public['k'].astype(float)
    move = np.stack([np.zeros_like(v.motion['ray']), *[v.motion[p] for p in ray.METHODS]],2)
    move = move.transpose(0,3,2,1,4)
    available = np.stack([v.valid,*[v.mask[p] for p in ray.METHODS]],-1)
    move = np.where(available[..., None,None],move,0.)
    # A static hypothesis remains numerically defined at invalid sites, but the
    # site is always excluded from supervision, scoring and nomination.
    check(v.valid.any(1).all(), 'no measured centre')
    positions, visibility = [], []
    features = [np.broadcast_to(v.point[:,:,None,:], move.shape[:3]+(3,))/RADIUS,
                np.arcsinh(move.reshape(*move.shape[:3],9)/RADIUS)]
    for t,f in enumerate(TIMES):
        q, known, inside, err = queries(v.point[:,:,None]+move[:,:,:,t], k, depth[:,f])
        positions.append(q)
        visibility.append(known)
        features.append(np.stack([inside, known, np.arcsinh(err/RADIUS)],-1))
    # Preserve the signed range changes and explicit missingness. No future rays.
    recent = np.concatenate([np.arcsinh(v.delta/RADIUS),v.observed],1).transpose(0,2,1)
    features.append(np.broadcast_to(recent[:,:,None,:], move.shape[:3]+(recent.shape[-1],)))
    local = np.concatenate(features,-1)
    check(np.isfinite(local).all() and local.shape[-1]==66, 'public features')

    def tensor(a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a),device=device,dtype=dtype)

    xyz, plane, action, move = map(tensor,(v.point,v.plane,v.action,move))
    gaps = []
    for i in range(0,n,6):
        rows = slice(i,i+6)
        gaps.append(torch.stack([clearance(xyz[rows],move[rows,:,j].transpose(1,2),
                                          plane[rows], action[rows]) for j in range(len(PATHS))], -1))
    return Bank(tensor(local),tensor(np.stack(positions,-1), torch.long),
                tensor(np.stack(visibility,-1),torch.bool),move,tensor(available,torch.bool),
                tensor(v.valid, torch.bool),torch.cat(gaps),xyz,plane,action)


def visual_pairs(tokens, address, visible, same):
    b, _, n, channels = tokens.shape
    now = tokens[:,-1,:,None].expand(-1,-1,address.shape[2],-1)
    result = [now]
    for slot in range(len(TIMES)):
        old = tokens[:,slot]
        if same:
            matched = old[:,:,None].expand_as(now)
        else:
            ids = address[...,slot].reshape(b,-1,1)
            matched = old.gather(1,ids.expand(-1,-1,channels)).reshape_as(now)
        result.append(torch.where(visible[...,slot,None], matched-now, 0.))
    return torch.cat(result,-1)


class Transport(nn.Module):
    """One shared compatibility function over paths, no privileged input."""
    def __init__(self, arm, channels=6144, width=12):
        super().__init__()
        if arm not in TRAINED:
            raise ValueError(arm)
        self.arm = arm
        self.width = width
        self.project = nn.Sequential(nn.Linear(channels,width,bias=False),nn.LayerNorm(width))
        self.score = nn.Sequential(nn.Linear(66+3*width,48),nn.SiLU(),nn.Linear(48,32),
                                   nn.SiLU(),nn.Linear(32,2))

    def forward(self, h, bank, *, redirect=False):
        if self.arm == 'geometry':
            paired = bank.local.new_zeros((*bank.local.shape[:3], 3*self.width))
        else:
            # f.TAPS is 0,24,36,44,48. Do not equate slot 44 with stamp 42.
            pieces = [self.project(h[:,t]) for t in (1,2,4)]
            tokens = torch.stack(pieces,1)
            if self.arm == 'misplaced':
                tokens = tokens.roll(tokens.shape[2]//2,2)
            paired = visual_pairs(tokens,bank.address,bank.visible,redirect or self.arm=='same')
        joint = self.score(torch.cat((bank.local, paired),-1))
        logw = normalize(joint[...,0], bank)
        source = (joint[...,1]*logw.exp()).sum(-1)
        return source, logw


def normalize(raw, bank):
    """Ignore an unobserved site, including in exported weights. Treat exact duplicates once."""
    safe = bank.available.clone()
    safe[...,0] |= ~bank.valid
    # Coincident paths have identical geometry and query addresses. Each
    # equivalence class gets one vote even when a stationary site is repeated.
    paths = bank.motion.flatten(-2)
    identical = (paths.unsqueeze(-2)==paths.unsqueeze(-3)).all(-1)
    multiplicity = (identical & safe.unsqueeze(-2)).sum(-1).clamp_min(1)
    scores = raw-multiplicity.to(raw.dtype).log()
    return F.log_softmax(scores.masked_fill(~safe,-torch.inf),-1)


def label_motion(b, mask, displacement):
    """Training only. Use past-position supervision, never a true future pose."""
    observed = torch.where(mask[:,None,:,None],displacement,0.)
    reference = clearance(b.xyz,observed,b.plane,b.action)
    check(torch.isfinite(reference).all(), 'history-derived action target')
    return torch.sigmoid(-reference/RADIUS)


def loss(source, logw, bank, mask, offset, reference):
    neg = bank.valid & ~mask
    if not (mask.any() and neg.any()) or (mask & ~bank.valid).any():
        raise ValueError('missing classes')
    identity = .5*(F.softplus(-source[mask]).mean()+F.softplus(source[neg]).mean())
    err = bank.motion-offset.transpose(1,2)[:,:,None]
    vector = torch.linalg.vector_norm(err[mask],dim=-1).mean(-1)/RADIUS
    dist = logw[mask].exp()
    m = bank.motion[mask]
    pair = torch.linalg.vector_norm(m[:,:,None]-m[:,None],dim=-1).mean(-1)/RADIUS
    position = ((dist*vector).sum(-1) -
                .5*(dist[:,:,None]*dist[:,None,:]*pair).sum((1,2))).mean()
    # Equal weight to each informative site. Exclude actions for which no
    # admissible path can change the local classification.
    yes = bank.gap < -.001
    valid = bank.available[:,None]
    contrast = mask[:,None] & (yes & valid).any(-1) & (~yes & valid).any(-1)
    prob = (logw[:,None].exp()*torch.sigmoid(-bank.gap/RADIUS)).sum(-1)
    # A batch can have no separating proposal. The empty sum contributes
    # zero gradient and the observed count is retained in the trace.
    counts = contrast.sum(1)
    value = ((prob-reference.float()).square()*contrast).sum(1)/counts.clamp_min(1)
    action = value.sum()/(counts>0).sum().clamp_min(1)
    return torch.stack((identity,position,action)),contrast.sum()


def outputs(source, logw, bank):
    mean = (logw.exp()[...,None,None]*bank.motion).sum(2).transpose(1,2)
    # Integrate each path's soft proximity, then combine with the same
    # membership logit. Collapse is the matched trajectory-mean ablation.
    value = torch.logsumexp(logw[:,None]+F.logsigmoid(-bank.gap/RADIUS),-1)
    marginal = (F.logsigmoid(source[:,None])+value).masked_fill(~bank.valid[:,None],-1.e4)
    collapsed = concern(source,clearance(bank.xyz,mean,bank.plane,bank.action),bank.valid)
    return dict(source=source, motion=mean, moving=marginal, collapsed=collapsed, weights=logw.exp()*bank.valid[...,None])
