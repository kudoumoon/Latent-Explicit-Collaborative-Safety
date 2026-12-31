"""M16. Frame-wise source motion shared across all candidates, fitted before nomination."""
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68F_relations.score import check
from . import material_edges as me, material_model as mm

ARMS = ('geometry', 'hy', 'shifted')
MODES = ('rigid', 'point', 'translation')
TIMES = (24, 36, 42)
D = me.DIM + 6


class Edges(NamedTuple):
    geometry: torch.Tensor
    hy: torch.Tensor
    shifted: torch.Tensor
    visibility: torch.Tensor
    offset: torch.Tensor


@torch.no_grad()
def observations(public, tokens, bank):
    """Three physical times. No HY reading at t=42. Use each stamp's actual depth."""
    e = me.build(public, tokens)
    z = torch.as_tensor(public['z'][:, [42, 48]], device=tokens.device,
                        dtype=torch.float32).flatten(2)
    addr, dx, dy = me.align.window(tokens.device)
    check(torch.equal(addr, e.addr) and torch.equal(e.xyzn, bank.xyz), 'decision frame')
    spatial = ((dx.abs()+dy.abs()) == 0, dx.abs()/me.align.RADIUS, dy.abs()/me.align.RADIUS,
               (dx*dx+dy*dy).sqrt()/me.align.RADIUS)
    ok = (z[:, 1, :, None] > 0) & (z[:, 0, addr.clamp_min(0)] > 0) & (addr >= 0)
    geom = torch.stack([me._geometry(now, old, addr.clamp_min(0), spatial) for old, now in z])
    geom = geom.masked_fill(~ok[..., None], 0.)
    # Backproject old pixels independently of the visibility of the current ray.
    y, x = np.divmod(np.arange(me.align.N), 52)
    uv = np.stack((12*x+6, 12*y+6, np.ones_like(x)), -1)
    rays = uv @ np.linalg.inv(public['k'].astype(float)).transpose(0, 2, 1)
    late = torch.as_tensor(public['z'][:, 42].reshape(len(z), -1, 1)*rays,
                           device=z.device, dtype=z.dtype)
    old = torch.cat([e.xyz, late[:, None]], 1)
    vis = torch.cat([e.valid, ok[:, None]], 1)
    pos = old[:, :, addr.clamp_min(0)]
    delta = (pos-bank.xyz[:, None, :, None]).masked_fill(~vis[..., None], 0.)
    return Edges(torch.cat([e.geometry, geom[:, None]], 1), e.hy, e.shifted, vis, delta)


class Motion(NamedTuple):
    past: torch.Tensor
    inverse: torch.Tensor
    mean: torch.Tensor
    point: torch.Tensor
    available: torch.Tensor
    rotation: torch.Tensor
    spectrum: torch.Tensor
    effective: torch.Tensor
    residual: torch.Tensor


def solve(current, offset, weight, available):
    """Row-vector weighted Procrustes. T(x)=(x-mu)R+nu. Keep all solves in FP64."""
    x, d, w = current.double()[:, None], offset.double(), weight.double()
    check(w.shape == d.shape[:-1] == available.shape and (w >= 0).all()
          and not w[~available].any() and (w.sum(-1) > 0).all(), 'support')
    w = w/w.sum(-1, keepdim=True)
    n_eff = w.square().sum(-1).reciprocal()
    mu = (w[..., None]*x).sum(-2, keepdim=True)
    mean = (w[..., None]*d).sum(-2, keepdim=True)
    y = x+d
    nu = mu+mean
    cov = ((x-mu)*w[..., None]).transpose(-1, -2) @ (y-nu)
    u, s, vt = torch.linalg.svd(cov, full_matrices=False)
    check(torch.isfinite(s).all() and (s[..., 1] > 1.e-10*s[..., 0]).all(),
          'non-identifiable rotation')
    sign = torch.linalg.det(u @ vt).detach().sign()
    ones = torch.ones_like(sign)
    r = (u*torch.stack((ones, ones, sign), -1)[..., None, :]) @ vt
    predicted = (x-mu) @ r + nu
    forward = (x-nu) @ r.transpose(-1, -2) + mu
    mse = ((predicted-y).square().sum(-1)*w).sum(-1)
    # clearance() reflects its input. Send x-T^{-1}(x), not T(x)-x.
    return Motion((predicted-x).to(offset), (x-forward).to(offset),
                  mean.to(offset).expand_as(offset), offset, available, r, s, n_eff, mse)


def normalise(logits, mask):
    """Empty neighbourhoods have zero mass, never a match at a padded location."""
    ok = mask.any(-1)
    x = logits.masked_fill(~mask, -torch.inf)
    return torch.softmax(x.masked_fill(~ok[..., None], 0.), -1)*mask


class RigidField(nn.Module):
    def __init__(self, arm):
        super().__init__()
        check(arm in ARMS, 'rigid arm')
        self.arm = arm
        self.edge = nn.Sequential(nn.Linear(D, 16), nn.SiLU(), nn.Linear(16, 2))

    def forward(self, obs, source, xyz, rows, *, override=None):
        valid, delta = obs.visibility[rows], obs.offset[rows]
        geometry = obs.geometry[rows]
        if self.arm == 'geometry':
            visual = torch.zeros_like(delta)
        else:
            earlier = getattr(obs, self.arm)[rows] if override is None else override
            visual = torch.cat((earlier, torch.zeros_like(delta[:, 2:])), 1)
        inputs = torch.cat((geometry, (delta/mm.RADIUS).asinh(), visual), -1)
        pair, trust = self.edge(inputs).unbind(-1)
        p = normalise(pair, valid)
        local = (p[..., None]*delta).sum(-2)
        present = valid.any(-1)
        vote = (p*trust).sum(-1) + F.logsigmoid(source[rows, None])
        w = normalise(vote, present)
        return solve(xyz[rows], local, w, present)


def terms(value, mask, truth):
    """Every history gets equal weight. No point is silently treated as stationary."""
    def error(prediction, select):
        check(select.any(-1).all(), 'observed training centres')
        diff = F.smooth_l1_loss(prediction/mm.RADIUS, truth/mm.RADIUS, reduction='none')
        return ((diff.sum(-1)*select).sum(-1)/select.sum(-1)).mean()
    return torch.stack([error(value.past, mask[:, None].expand_as(value.available)),
                        error(value.point, mask[:, None] & value.available)])


def support(bank, source, motion, valid):
    gap = mm.clearance(bank.xyz, motion, bank.plane, bank.action)
    check(torch.isfinite(gap).all(), 'nonfinite sweep')
    return source.sigmoid()[:, None]*(gap < -.001)*valid[:, None]
