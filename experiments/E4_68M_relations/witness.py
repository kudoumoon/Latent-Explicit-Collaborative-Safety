"""M4. Locally supervised support, frozen before monotone hazard readout."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68F_relations.model import mean_masked
from experiments.E4_68G_relations.transport import paired
from .model import state_logprob, statistics


ARMS = ('witness', 'geometry', 'misplaced', 'noswap', 'unbound')


class Fixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, inputs):
        obs, action, bias, _, g, sphere = inputs[:6]
        last = bias[..., -obs.size(2):]
        x = torch.cat((action, g[..., None].clamp(-8, 1), sphere[..., None],
                       last.amax(-1, keepdim=True)), -1)
        return g + self.net(x).squeeze(-1)


class Witness(nn.Module):
    def __init__(self, arm, channels=6144, width=24):
        super().__init__()
        if arm not in ARMS[:-1]:
            raise ValueError(arm)
        self.arm = arm
        self.width = width
        self.project = nn.Sequential(nn.Linear(channels, width, bias=False), nn.LayerNorm(width))
        self.field = nn.Sequential(nn.Linear(17+3*width, width), nn.SiLU(),
                                   nn.Linear(width, width), nn.LayerNorm(width))
        self.command = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width*3))
        self.offset = nn.Linear(width, 3)
        self.near = nn.Sequential(nn.Linear(6, 12), nn.SiLU(), nn.Linear(12, 2))

    def forward(self, history, inputs):
        obs, action, bias, arrival, _, _, motion, index, weight = inputs
        b, t, n, _ = obs.shape
        a = action.size(1)
        if self.arm == 'geometry':
            v = obs.new_zeros(b, t, n, self.width)
        else:
            v = self.project(history)
            if self.arm == 'misplaced':
                v = v.roll(n//2, 2)
        avg, delta, mass = paired(v, index, weight)
        x = self.field(torch.cat((obs, mass, avg, delta, delta.abs()), -1)).flatten(1, 2)
        q = self.command(action).view(b, a*3, self.width)
        scores = torch.bmm(q, x.transpose(1, 2)).view(b, a, 3, t*n) / self.width**.5
        locate, available, signed = (scores+self.offset(x).transpose(1, 2)[:, None]).unbind(2)
        # This sensor interaction is per site. No max-motion skip path to the final alarm.
        path = torch.cat((motion, bias[:, :, None, -n:], arrival[:, :, None, -n:]), 2)
        support, event = self.near(path.transpose(-1, -2)).unbind(-1)
        return dict(site=locate+bias, avail=available[..., -n:]+support,
                    point=signed[..., -n:]+event)


def change(logits, labels):
    """Only same parent, address and action, and both labels known."""
    s = logits.unflatten(0, (-1, 3))
    y = labels.reshape_as(s)
    eligible = (y[:, :, None] == 1) & (y[:, None] == 0)
    # Give every eligible history-action transition equal weight across its sites.
    cost = F.softplus(s[:, None]-s[:, :, None])
    avg = (cost*eligible).sum(-1)/eligible.sum(-1).clamp_min(1)
    return mean_masked(avg, eligible.any(-1))


def local_loss(values, where, labels, arm):
    marked = labels >= 0
    label = labels == 1
    coverage = F.binary_cross_entropy_with_logits(values['avail'], marked.float())
    site_loss = F.binary_cross_entropy_with_logits(values['point'], label.float(), reduction='none')
    physical = mean_masked(site_loss, marked)
    diff = change(values['point'], labels)
    pos = where.flatten(2)
    score = values['site'].log_softmax(-1)
    locate = mean_masked(-torch.logsumexp(score.masked_fill(~pos, -1.e4), -1), pos.any(-1))
    total = coverage + physical + .12*locate
    if arm != 'noswap':
        total = total + .18*diff
    return total, torch.stack((coverage, physical, locate, diff)).detach()


def summary(avail, point, unbound=False):
    if unbound:
        point = point.roll(point.size(-1)//2, -1)
    mass = F.logsigmoid(avail)+F.logsigmoid(point)
    return torch.stack((mass.amax(-1), mass.logsumexp(-1)), -1)


def calibrate(x, code, iterations=200):
    """Two convex logistic fits on frozen training rows. Positive slopes via projection."""
    if x.requires_grad or x.shape != (*code.shape, 2):
        raise ValueError('frozen action features required')
    x = x.detach().cpu().double()
    code = code.cpu()
    target = (code//2).double()
    fixed = code % 2
    if set(code.unique().tolist()) != set(range(4)):
        raise ValueError('missing state in training complement')
    mu = x.mean((0, 1))
    scale = x.std((0, 1), correction=0)
    if not (torch.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError('constant or invalid evidence')
    z = (x-mu)/scale
    weights = torch.zeros((2, 2), dtype=z.dtype, requires_grad=True)
    bias = torch.zeros(2, dtype=z.dtype, requires_grad=True)
    opt = torch.optim.Adam([weights, bias], lr=.05)
    trace = []
    for _ in range(iterations):
        opt.zero_grad(set_to_none=True)
        r = (z @ weights.T+bias).gather(-1, fixed[..., None]).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(r, target) + .005*weights.square().sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            weights.clamp_(min=0.)
        trace.append(float(loss.detach()))
    if not torch.isfinite(torch.tensor(trace)).all():
        raise ValueError('invalid readout')
    w = weights.detach()/scale
    return dict(weight=w, bias=bias.detach()-w @ mu, trace=trace)


def readout(x, fixed_logit, fitted):
    conditional = x @ fitted['weight'].to(x).T + fitted['bias'].to(x)
    lp = state_logprob(fixed_logit, conditional)
    risk, active = statistics(lp)
    return dict(risk=risk.sigmoid(), state=lp.exp(), active=active.sigmoid())
