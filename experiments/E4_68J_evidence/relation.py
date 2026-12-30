"""J3. Rival physical causes. Motion-conditioned reuse of the source distribution."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68F_relations import relook as ray
from experiments.E4_68H_relations.interval import _half_distances
from experiments.E4_68H5_update.motion import describe
from experiments.E4_68G_relations.model import loss
from .model import Evidence, Design

MODES = ('source', 'union', 'sever', 'geo', 'mean', 'roll')


CHAIN = {'chain': 'source', 'product': 'source', 'maskmax': 'source',
         'chain_geo': 'geo', 'chain_mean': 'mean', 'chain_roll': 'roll', 'chain_sever': 'sever'}


def reduce_risk(fixed, moving, arm):
    if arm not in CHAIN or arm == 'maskmax':
        return torch.maximum(fixed, moving)
    # P(F or A) = P(F) + (1-P(F)) P(A | not F).
    return torch.logsumexp(torch.stack((fixed, moving, fixed + moving)), 0)


def references(x, device):
    """H5's four signed support fields before its spatial maximum. No paid pixels."""
    z = x['z'][:, ray.FRAMES].reshape(39, 3, -1)
    y, u = np.divmod(np.arange(1560), 52)
    motion, sphere = [], []
    for depth, k, actions in zip(z, x['k'], x['action'], strict=True):
        basis = ray.motion_basis(actions)
        vec = ray.rays(12*u+6, 12*y+6, k, np.eye(3))
        unit = vec @ basis
        path = actions @ basis
        now = depth[-1, :, None] * vec
        near = ray.swept_distance(now[depth[-1] > 0], actions).min(1)
        sphere.append(((.199-near)/ray.RADIUS).clip(-8, 1))
        points = depth[-1, :, None]*unit
        velocities = 4.*np.diff(depth, axis=0)[..., None]*unit

        def kernel(relative):
            return np.exp(-.5*(_half_distances(points, relative)/ray.RADIUS)**2)

        base = kernel(path[:, None, :])
        d, e = (kernel(path[:, None, :]-v)-base for v in velocities)
        m = np.stack([np.maximum(0., np.minimum(d*s, e*s)) for s in (1., -1.)], axis=2)
        m[..., ~(depth > 0).all(0)] = 0.
        expected, _ = describe(depth, unit, path)
        check = np.stack((m.max(-1), m.mean(-1)), -1).reshape(expected.shape)
        ray.check(np.allclose(check, expected, rtol=0., atol=1.e-10), 'H5 marginal mismatch')
        motion.append(m.reshape(len(path), 4, -1))
    features = np.stack(sphere)
    ray.check(np.array_equal(features, features[::3].repeat(3, axis=0)), 'fixed geometry')
    return tuple(torch.as_tensor(np.array(v), dtype=torch.float32, device=device)
                 for v in (features, motion))


def association(site, votes, motion):
    """Read local votes conditionally on each motion hypothesis, preserving its strength.

    Under independent coupling E_q[m*v] becomes E_q[m] E_q[v]. The site scores,
    the marginal motion peaks, and the marginal hidden votes are unchanged.
    """
    q = site.softmax(-1)
    # The ratio is invariant to a common scale per channel. Remove tiny
    # positive motion peaks BEFORE normalization to avoid overflow in backward.
    peak = motion.amax(-1)
    scale = torch.where(peak > 0, peak, torch.ones_like(peak))
    shape = (motion.double()/scale.double().unsqueeze(-1)).to(q.dtype)
    support = q.unsqueeze(-2) * shape
    value = votes.tanh()
    marginal = (q*value).sum(-1, keepdim=True)
    numerator = (support*value.unsqueeze(-2)).sum(-1)
    denom = support.sum(-1)
    local = numerator / torch.where(denom > 0, denom, torch.ones_like(denom))
    return peak, local, marginal


class Competition(Evidence):
    def __init__(self, mode, channels=6144, width=12):
        self.rule = mode
        mode = CHAIN.get(mode, mode)
        if mode not in MODES:
            raise ValueError(mode)
        content = {'geo': 'geometry', 'mean': 'global'}.get(mode, 'local')
        super().__init__(Design(False, False, content), channels, width)
        self.arm = mode
        # Two coordinates of a single event. Only the fixed coordinate is time invariant.
        self.stationary = nn.Sequential(nn.Linear(6, 12), nn.SiLU(), nn.Linear(12, 1))
        self.scale = nn.Parameter(torch.zeros(4))
        self.register_buffer('signs', torch.tensor([1., -1., 1., -1.]))

    def forward(self, h, inputs):
        *common, sphere, motion, index, weight = inputs
        if self.arm == 'roll':
            h = h.roll(h.size(2)//2, 2)
        out = super().forward(h, (*common, index, weight))
        act, g = common[1], common[4]
        cov = torch.cat((act, g.clamp(-8, 1).unsqueeze(-1), sphere.unsqueeze(-1)), -1)
        fixed = g + self.stationary(cov).squeeze(-1)
        peak, local, average = association(out[1][:, :, -1], out[5], motion)
        signed = self.signs * self.scale.exp() * peak

        def conditional(context):
            return out[0] + (signed*(1 + context)).sum(-1)

        independent = conditional(average)
        active = independent if self.arm == 'sever' else conditional(local)
        risk = reduce_risk(fixed, active, self.rule)
        return (risk, *out[1:6], fixed, active, reduce_risk(fixed, independent, self.rule))


def objective(out, labels, mode):
    # Never fill an ambiguous owner label from the other one.
    base, parts = loss(out[:6], labels[:4], 'early')
    target = labels[4]
    logits = torch.stack(out[6:8], -1)
    if mode == 'union':
        target = labels[0].unsqueeze(-1).expand_as(target)
    errors = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    terms = errors.mean((0, 1))
    if mode in CHAIN and mode != 'product':
        mask = 1.-target[..., 0]
        terms = torch.stack((terms[0], (mask*errors[..., 1]).sum()/mask.sum()))
    total = base + terms.mean()
    return total, torch.cat((parts, terms.detach(), (out[6] >= out[7]).float().mean().view(1)))
