"""M16c. Supervise two conditional distributions before estimating a pose.

The first chooses a current ray for estimating a common motion. The second
selects an old observation conditional on the ray. Neither sees actions.
"""
import torch
from torch import nn

from . import rigid_field as rf
from .train import f

REG = .001
ITER = 64


def nearest(delta, target, valid):
    """Target on observable *returns*, not a certificate of material identity."""
    distance = (delta.double()-target.double()[..., None, :]).square().sum(-1)
    score = distance.masked_fill(~valid, torch.inf)
    tied = valid & (score == score.amin(-1, keepdim=True))
    f.check(tied.any(-1).all(), 'no valid historical centre')
    return tied.double()/tied.sum(-1, keepdim=True)


def fit(x, valid, teacher, mass):
    """A convex conditional log-linear fit. No random negatives or resampling."""
    x, teacher, mass = x.double(), teacher.double(), mass.double()
    f.check(x.shape[:-1] == valid.shape == teacher.shape and mass.shape == x.shape[:-2]
            and torch.isfinite(x).all() and (mass > 0).all() and (teacher >= 0).all()
            and not teacher[~valid].any() and torch.allclose(teacher.sum(-1),
            torch.ones_like(mass), atol=1.e-9, rtol=0), 'conditional samples')
    w = nn.Parameter(x.new_zeros(x.shape[-1]))
    opt = torch.optim.LBFGS([w], max_iter=ITER, line_search_fn='strong_wolfe',
                            tolerance_grad=1.e-8, tolerance_change=1.e-11)
    total = mass.sum()
    trace = []

    def closure():
        opt.zero_grad(set_to_none=True)
        score = x @ w
        logz = score.masked_fill(~valid, -torch.inf).logsumexp(-1)
        loss = ((logz-(teacher*score).sum(-1))*mass).sum()/total + REG*.5*w.square().sum()
        loss.backward()
        trace.append(torch.stack([loss.detach(), w.grad.norm()]))
        return loss

    opt.step(closure)
    closure()
    values = torch.stack(trace)
    f.check(torch.isfinite(values).all() and torch.isfinite(w).all(), 'density fit')
    return w.detach(), values.cpu().tolist()


def visual(obs, ids, arm):
    if arm == 'geometry':
        return torch.zeros_like(obs.offset[ids])
    f.check(arm in ('hy', 'shifted'), 'invalid arm')
    old = getattr(obs, arm)[ids]
    return torch.cat((old, old.new_zeros((len(ids), 1, *old.shape[2:]))), 1)


def match_features(geom, delta, look):
    dist = (delta/rf.mm.RADIUS).asinh()
    return torch.cat([geom, dist, dist.abs(), look], -1)


def trust_features(obs, source, xyz, ids, arm):
    """Current and same-ray time series with explicit visibility observations."""
    centre = rf.me.align.K//2
    valid = obs.visibility[ids, :, :, centre]
    change = obs.geometry[ids, :, :, centre, 4]
    sequence = torch.cat((valid.transpose(1, 2).float(), change.transpose(1, 2)), -1)
    here = torch.cat([source[ids, :, None], (xyz[ids]/rf.mm.RADIUS).asinh(), sequence], -1)
    if arm == 'geometry':
        old = change.new_zeros((*change.shape, 3))
    else:
        early = getattr(obs, arm)[ids, :, :, centre]
        old = torch.cat((early, torch.zeros_like(early[:, :1])), 1)
    return torch.cat((here[:, None].expand(-1, 3, -1, -1), old,
                      change[..., None], change.abs()[..., None], valid[..., None]), -1)


def conditional_match(obs, tr, arm, lab):
    mask, target = lab
    good = mask[:, None] & obs.visibility[tr].any(-1)
    count = good.sum(-1)
    f.check((count > 0).all(), 'empty supervised history')
    i, t, s = torch.where(good)
    rows = torch.as_tensor(tr, device=i.device)[i]
    delta = obs.offset[rows, t, s]
    geom = obs.geometry[rows, t, s]
    valid = obs.visibility[rows, t, s]
    look = torch.zeros_like(delta)
    if arm != 'geometry':
        early = t < 2
        look[early] = getattr(obs, arm)[rows[early], t[early], s[early]]
    x = match_features(geom, delta, look)
    label = nearest(delta, target[i, t, s], valid)
    return fit(x, valid, label, 1./count[i, t].double())


def conditional_trust(obs, tr, arm, mask, source, xyz):
    valid = obs.visibility[tr].any(-1)
    ok = mask[:, None] & valid
    f.check(ok.any(-1).all(), 'empty vote')
    label = ok.double()/ok.sum(-1, keepdim=True)
    x = trust_features(obs, source, xyz, tr, arm)
    return fit(x, valid, label, torch.ones_like(label[..., 0]))


class Density(nn.Module):
    def __init__(self, arm, pair, vote):
        super().__init__()
        self.arm = arm
        self.register_buffer('pair', pair)
        self.register_buffer('vote', vote)

    def weights(self, obs, source, xyz, ids):
        delta, valid = obs.offset[ids], obs.visibility[ids]
        x = match_features(obs.geometry[ids], delta, visual(obs, ids, self.arm))
        p = rf.normalise(x.double() @ self.pair, valid)
        offset = (p[..., None]*delta).sum(-2).float()
        features = trust_features(obs, source, xyz, ids, self.arm)
        w = rf.normalise(features.double() @ self.vote, valid.any(-1))
        return offset, w


def prior_weights(model, obs, source, rows):
    """Recover the M16a vote and correspondence exactly before substitution."""
    delta, valid = obs.offset[rows], obs.visibility[rows]
    x = torch.cat((obs.geometry[rows], (delta/rf.mm.RADIUS).asinh(),
                   visual(obs, rows, model.arm)), -1)
    score, trust = model.edge(x).unbind(-1)
    p = rf.normalise(score, valid)
    w = rf.normalise((p*trust).sum(-1)+nn.functional.logsigmoid(source[rows, None]),
                     valid.any(-1))
    return (p[..., None]*delta).sum(-2), w
