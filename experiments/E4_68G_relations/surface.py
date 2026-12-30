"""G9. Predict changes of a local relation, then evaluate the same event for each action."""
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68F_relations.relook import check, motion_basis, RADIUS, swept_distance
from .transport import TAPS

ARMS = ('surface', 'depth', 'links', 'broadcast', 'single')
POSTS = ('measured', 'coverage', 'mirror')


class View(NamedTuple):
    xyz: torch.Tensor       # [B,T,N,3] camera coordinates, metres
    valid: torch.Tensor     # [B,T,N]
    plane: torch.Tensor     # orthogonal projector [B,3,3], no basis axes as features
    actions: torch.Tensor   # [B,A,3] displacements over 1 s
    g: torch.Tensor         # frozen F static prior [B,A]

    def subset(self, ids):
        return View(*(x[ids] for x in self))

    @property
    def center(self):
        return self.xyz[:, -1] @ self.plane


def view(data, device):
    """Reconstruct centres from raw metre poses, without the HY camera rescaling."""
    z, valid, pose, k, action = (data[key] for key in ('z', 'valid', 'pose', 'k', 'action'))
    check(np.allclose(pose[:, -1], np.eye(4), rtol=0., atol=1.e-9), 'decision frame')
    check(np.isfinite(z).all() and np.array_equal(valid, z > 0) and
          valid[:, -1].reshape(len(z), -1).any(1).all(), 'validity')
    bases = np.stack([motion_basis(a) for a in action])
    plane = bases @ bases.transpose(0, 2, 1)
    check(np.allclose(plane @ plane, plane, atol=1.e-9, rtol=0.) and
          np.allclose(plane.transpose(0, 2, 1), plane, atol=1.e-9, rtol=0.) and
          np.allclose(action @ plane, action, rtol=0., atol=1.e-6), 'movement plane')
    y, x = np.divmod(np.arange(1560), 52)
    pixels = np.stack((12*x+6, 12*y+6, np.ones_like(x)), -1)
    rays = pixels @ np.linalg.inv(k).transpose(0, 2, 1)
    depth = z[:, TAPS].reshape(len(z), 5, -1)
    mask = valid[:, TAPS].reshape(depth.shape)
    xyz = depth[..., None] * rays[:, None]
    camera = pose[:, TAPS]
    xyz = xyz @ camera[:, :, :3, :3].swapaxes(-2, -1) + camera[:, :, None, :3, 3]
    # Each history is independent, including when the public candidate order changes.
    g = []
    for i, basis in enumerate(bases):
        keep = mask[i, -1]
        points = depth[i, -1, keep, None] * (rays[i, keep] @ basis)
        d = swept_distance(points, action[i] @ basis).min(1)
        g.append((RADIUS-.001-d)/RADIUS)
    g = np.stack(g)
    fields = (np.where(mask[..., None], xyz, 0.), mask, plane, action, g)
    return View(*(torch.as_tensor(v, dtype=torch.bool if v.dtype == bool else torch.float32,
                                  device=device) for v in fields))


def closest(start, end):
    """Exact point-to-segment distance. Relative rest uses the common endpoint."""
    diff = end-start
    norm2 = diff.square().sum(-1, keepdim=True)
    t = -(start*diff).sum(-1, keepdim=True)/torch.where(norm2 > 0., norm2, 1.)
    return torch.linalg.vector_norm(start+diff*t.clamp(0., 1.), dim=-1)


def swept(center, action, motion):
    """Independent action clocks. Knots are cumulative displacements at .5 and 1 seconds."""
    x, a = center[:, None], action[:, :, None]
    mid = x + motion[:, None, :, 0] - .5*a
    end = x + motion[:, None, :, 1] - a
    return torch.minimum(closest(x, mid), closest(mid, end))


def log_mass(distance, valid):
    return torch.logsumexp((-distance/RADIUS).masked_fill(~valid[:, None], -torch.inf), dim=-1)


def warning(obs, motion, anchor=None):
    center = obs.center
    valid = obs.valid[:, -1]
    d = swept(center, obs.actions, motion)
    if anchor is None:
        stationary = swept(center, obs.actions, torch.zeros_like(motion))
        anchor = log_mass(stationary, valid)
    return obs.g + (log_mass(d, valid)-anchor), d, anchor


def gather(x, index):
    """[B,T,N,C] -> [B,T,N,K,C], address -1 always has zero mass downstream."""
    b, t, n, k = index.shape
    idx = index.clamp_min(0).long().reshape(b, t, n*k, 1)
    return x.gather(2, idx.expand(-1, -1, -1, x.size(-1))).view(b, t, n, k, -1)


def inbound(tokens, index, weight, restore_channels=0):
    """Four earlier slots point into the final slot. Keep rejection and multiplicity visible."""
    ref = tokens[:, -1:].expand(-1, 4, -1, -1)
    t = tokens[:, :4, :, None].expand(-1, -1, -1, weight.size(-1), -1)
    if restore_channels:
        # Change HY content only. Preserve the incoming graph, geometry, masks and weights.
        same = gather(tokens[:, :4, :, :restore_channels], index[:, :4])
        t = torch.cat((same, t[..., restore_channels:]), dim=-1)
    source = torch.cat((t, torch.ones_like(t[..., :1])), dim=-1)*weight[:, :4, :, :, None]
    idx = index[:, :4].long().clamp_min(0).flatten(2)[..., None]
    accum = torch.zeros_like(source[:, :, :, 0])
    accum = accum.scatter_add(2, idx.expand(-1, -1, -1, accum.size(-1)), source.flatten(2, 3))
    mass = accum[..., -1:]
    diff = (accum[..., :-1]-ref*mass)/mass.clamp_min(1.)
    return torch.cat((diff, mass, (mass == 0).to(diff.dtype)), dim=-1)


def reverse(tokens, index, weight):
    """The final slot points to slot 2 (frame 36), it is not a fourth inverse map."""
    old = gather(tokens[:, 2:3], index[:, -1:])[:, 0]
    w = weight[:, -1, :, :, None]
    delta = ((old-tokens[:, -1, :, None])*w).sum(-2)
    mass = w.sum(-2)
    return torch.cat((delta, mass, (mass == 0).to(delta.dtype)), dim=-1)


def merge_reply(predicted, ids, reply, kind):
    """Only replace preselected, actually observed tiles. Zero coverage carries no vector."""
    check(kind in POSTS, 'reply intervention')
    idx = ids[..., None].expand(-1, -1, 7)
    old = predicted.gather(1, idx)
    v, support = reply[..., :6], reply[..., 6:]
    if kind == 'coverage':
        v = old[..., :6]
    elif kind == 'mirror':
        v = 2*old[..., :6] - v
    new = torch.cat((v, support), dim=-1)
    return predicted.scatter(1, idx, torch.where(support > 0, new, old))


def planar(values, plane):
    return (values.reshape(len(values), -1, 3) @ plane).reshape_as(values)


class Surface(nn.Module):
    """Action enters through relative motion, without an independent global risk bypass."""
    def __init__(self, mode, channels=6144, width=8):
        super().__init__()
        check(mode in ARMS, 'surface arm')
        self.mode = mode
        self.width = width
        self.project = nn.Linear(channels, width, bias=False)
        c = width+4
        count = width+4*c+5*(c+2)
        self.history = nn.Sequential(nn.Linear(count, 32), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(36, 32), nn.SiLU())
        self.expect = nn.Linear(32, 7)
        self.decode = nn.Sequential(nn.Linear(39, 32), nn.SiLU(), nn.Linear(32, 6))

    def encode(self, obs, h, edges, restore=False):
        index, weight = edges
        if self.mode in ('depth', 'links'):
            z = obs.xyz.new_zeros((*obs.xyz.shape[:-1], self.width))
        else:
            z = F.layer_norm(self.project(h), (self.width,))
        xyz = torch.cat((obs.xyz, obs.valid[..., None].to(z.dtype)), dim=-1)
        tokens = torch.cat((z, xyz), dim=-1)
        incoming = inbound(tokens, index, weight, self.width if restore else 0)
        past = (tokens[:, :4] - tokens[:, -1:]).transpose(1, 2).flatten(2)
        back = reverse(tokens, index, weight)
        history = torch.cat((z[:, -1], past, incoming.transpose(1, 2).flatten(2), back), dim=-1)
        history = self.history(history)
        if self.mode == 'broadcast':
            history = history.mean(1, keepdim=True).expand_as(history)
        state = self.context(torch.cat((xyz[:, -1], history), dim=-1))
        forecast = self.expect(state)
        flow = RADIUS*planar(forecast[..., :6], obs.plane)
        return state, torch.cat((flow, forecast[..., 6:].sigmoid()), dim=-1)

    def knots(self, obs, state, response):
        raw = torch.cat((state, response[..., :6]/RADIUS, response[..., 6:]), dim=-1)
        motion = RADIUS*self.decode(raw).reshape(*raw.shape[:-1], 2, 3)
        return planar(motion, obs.plane)
