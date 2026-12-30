"""M7b. Learn a history of a measured surface, score a candidate on one clock."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68F_relations.relook import RADIUS
from experiments.E4_68G_relations.surface import inbound

ARMS = ('material', 'geometry', 'misplaced', 'broadcast', 'terminal', 'static')
TIMES = (0., .25, .5, 1.)


class Material(nn.Module):
    """Each measured site predicts membership plus past positions relative to it.

    All heads observe only the history. A deterministic time-aligned readout
    projects the same material history into every proposed movement.
    """
    def __init__(self, arm, channels=6144, width=12):
        super().__init__()
        if arm not in ARMS[:-1]:
            raise ValueError(arm)
        self.arm = arm
        self.width = width
        self.project = nn.Sequential(nn.Linear(channels, width, bias=False), nn.LayerNorm(width))
        c = 16+width
        self.field = nn.Sequential(nn.Linear(c+4*(c+2), 48), nn.SiLU(),
                                   nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 10))

    def forward(self, h, x):
        obs, index, weight = x
        b, t, n, _ = obs.shape
        if self.arm == 'geometry':
            v = obs.new_zeros((b, t, n, self.width))
        else:
            v = self.project(h)
            if self.arm == 'broadcast':
                v = v.mean(2, keepdim=True).expand_as(v)
            elif self.arm == 'misplaced':
                v = v.roll(n//2, 2)
            elif self.arm == 'terminal':
                # Last HY slot can itself encode history. Geometry is unchanged.
                v = v[:, -1:].expand_as(v)
        z = torch.cat((obs, v), -1)
        past = inbound(z, index, weight).transpose(1, 2).flatten(2)
        fields = self.field(torch.cat((z[:, -1], past), -1))
        disp = fields[..., 1:].reshape(b, n, 3, 3).transpose(1, 2)*RADIUS
        return fields[..., 0], disp


def terms(logit, motion, valid, active, offset):
    """Training triples only. Unknown centres never enter either regression."""
    if (active & ~valid).any() or not active.any() or not (valid & ~active).any():
        raise ValueError('training source coverage')
    if not torch.equal(active[::3].repeat_interleave(3, 0), active):
        raise ValueError('terminal masks disagree')
    identity = .5*(F.softplus(-logit[active]).mean()+F.softplus(logit[valid & ~active]).mean())
    error = ((motion-offset)/RADIUS).transpose(1, 2)[active]
    level = F.smooth_l1_loss(error, torch.zeros_like(error))
    # Same current point, two different histories. Use only within-triple differences.
    diff = ((motion-offset)/RADIUS).unflatten(0, (-1, 3))
    delta = (diff-diff.roll(1, 1)).flatten(0, 1).transpose(1, 2)[active]
    contrast = F.smooth_l1_loss(delta, torch.zeros_like(delta))
    return torch.stack((identity, level, contrast))


def _closest(x, v, z, w):
    """Minimise squared distance to a vertical capsule axis for one linear segment.

    x,v are in-plane, z,w along its normal (stored as 3-vectors).
    The nearest pair is either interior to the axis or on one of its caps.
    """
    def dot(a, b):
        return (a*b).sum(-1, keepdim=True)

    def project(a, b):
        speed = dot(b, b)
        return (-dot(a, b)/torch.where(speed > 0, speed, 1.)).clamp(0., 1.)

    def at(u):
        h = (torch.linalg.vector_norm(z+w*u, dim=-1)-.3).relu()
        return (x+v*u).square().sum(-1)+h.square()

    # For the two cap minimisers use a unit normal. If both z and w vanish
    # the interior solution alone suffices.
    axis = F.normalize(torch.where(dot(z,z) > dot(w,w), z, w), dim=-1)
    best = at(project(x, v))
    for sign in (-1., 1.):
        u = project(x+z+sign*.3*axis, v+w)
        best = torch.minimum(best, at(u))
    return best


def clearance(point, motion, plane, actions):
    """Return [history, action, centre] metres. Mirror past displacements in time."""
    trail = torch.cat((point[:, None], point[:, None]-motion.flip(1)), 1)
    projected = (trail.flatten(1, 2) @ plane).reshape_as(trail)
    altitude = trail-projected
    swept = []
    for k, (a, b) in enumerate(zip(TIMES, TIMES[1:])):
        x = projected[:, k, None]-actions[:, :, None]*a
        y = projected[:, k+1, None]-actions[:, :, None]*b
        z = altitude[:, k, None]
        swept.append(_closest(x, y-x, z, altitude[:, k+1, None]-z))
    return torch.stack(swept).amin(0).sqrt()-RADIUS


def concern(source, gap, valid):
    """Ranking score, not a measured clearance or calibrated site probability."""
    if not valid.any(-1).all():
        raise ValueError('no valid centre')
    log_score = F.logsigmoid(source[:, None])+F.logsigmoid(-gap/RADIUS)
    return log_score.masked_fill(~valid[:, None], -1.e4)
