"""M5. The same spatial field induces a score surface over candidate motions."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68F_relations.relook import RADIUS
from experiments.E4_68G_relations.surface import inbound

ARMS = ('curve', 'geometry', 'broadcast', 'misplaced', 'nodelta', 'single')


def relative(center, action):
    """Project each visible point onto each one-second planar path. STOP arrives at zero."""
    point = center[:, None]
    move = action[:, :, None]
    sq = move.square().sum(-1, keepdim=True)
    clock = ((point*move).sum(-1, keepdim=True)/torch.where(sq > 0, sq, 1.)).clamp(0, 1)
    offset = point - move*clock
    dist = torch.linalg.vector_norm(offset, dim=-1)
    normal = F.normalize(offset, dim=-1)
    return dist, clock[..., 0], normal


def read(center, action, valid, coeff):
    """First order sensitivity to endpoint displacement, plus learned residual at the site."""
    dist, clock, normal = relative(center, action)
    priority, residual = coeff[..., 0], coeff[..., 1]
    velocity = coeff[:, None, :, 2:]
    correction = (normal*velocity).sum(-1)*clock + residual[:, None]
    local = dist - RADIUS + RADIUS*correction
    support = (priority[:, None]-dist/RADIUS).masked_fill(~valid[:, None], -1.e4)
    probability = support.softmax(-1)
    return dict(gap=(probability*local).sum(-1), support=support, local=local)


class Curve(nn.Module):
    """Action-independent incident history features, read through action-specific kernels."""
    def __init__(self, arm, channels=6144, width=12):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.width = width
        self.project = nn.Sequential(nn.Linear(channels, width, bias=False), nn.LayerNorm(width))
        # Each incoming relation carries geometry, appearance, support and missingness.
        c = 16+width
        self.field = nn.Sequential(nn.Linear(c+4*(c+2), 48), nn.SiLU(),
                                   nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 5))

    def encode(self, h, obs, index, weight):
        b, t, n, _ = obs.shape
        if self.arm == 'geometry':
            v = obs.new_zeros((b, t, n, self.width))
        else:
            v = self.project(h)
            if self.arm == 'broadcast':
                # At each slot every address sees the same appearance. Preserve temporal
                # contrast and allow nonlinear interactions with the full spatial field.
                v = v.mean(2, keepdim=True).expand_as(v)
            elif self.arm == 'misplaced':
                v = v.roll(n//2, 2)
            elif self.arm == 'single':
                v = v[:, -1:].expand_as(v)
        z = torch.cat((obs, v), -1)
        history = inbound(z, index, weight).transpose(1, 2).flatten(2)
        return self.field(torch.cat((z[:, -1], history), -1))

    def forward(self, h, x):
        obs, index, weight, center, action, valid = x
        coeff = self.encode(h, obs, index, weight)
        return read(center, action, valid, coeff)
