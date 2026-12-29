"""Local source and event predictions from two native HY blocks, in FP64."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def spatial(geo, segment, moves):
    """No observed reply or other prefix enters a site at this stage."""
    return torch.cat([geo, segment, moves.unsqueeze(-2).expand(*geo.shape[:-1], 2)], -1)


def head(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c))


class Reader(nn.Module):
    """One side, up to three consecutive prefixes. Exchangeable candidate tiles."""

    def __init__(self, mode='both', dim=2048):
        super().__init__()
        if mode not in ('both', 'b33', 'b15', 'geometry_only', 'no_future'):
            raise ValueError(mode)
        self.mode = mode
        self.layer = nn.ModuleList(nn.Linear(dim, 12, bias=False) for _ in range(2))
        self.anchor = head(12, 24, 16)
        self.content = head(12*8+2, 40, 24)
        self.probe = nn.Linear(16, 24)
        self.encode = head(40, 32, 20)
        self.exchange = head(60, 24, 20)
        self.future = head(20, 16, 3)
        self.write = head(62, 24, 20)
        self.source = nn.Linear(20, 1)
        self.conditional = nn.Linear(20, 1)
        self.event = nn.Linear(20, 1)
        self.register_buffer('offsets', torch.tensor([[-1., -1.], [1., -1.],
                                                       [-1., 1.], [1., 1.]]))
        self.register_buffer('legal', ~F.pad(torch.eye(9, dtype=torch.bool), (0, 0, 1, 0)))

    def observe(self, raw, geo):
        # raw [N,9,4,2,2,2048] retains four subcells, two times and both layers.
        if self.mode == 'geometry_only':
            raw = torch.zeros_like(raw)
        layers = {'b15': (0, 0), 'b33': (1, 1)}.get(self.mode, (0, 1))
        a, b = [torch.tanh(p(raw[..., l, :])) for l, p in zip(layers, self.layer)]
        t, u = a.unbind(-2)
        v, w = b.unbind(-2)
        offset = self.offsets.expand(*t.shape[:-1], 2)
        tokens = self.content(torch.cat((t, u, v, w, u-t, w-v, t*v, u*w, offset), -1))
        anchor = self.anchor(geo)
        query = self.probe(anchor).unsqueeze(-2)
        # A separate physical query for each prefix selects subcell content.
        value = tokens.unsqueeze(1)
        attn = ((query*value).sum(-1)/math.sqrt(24)).softmax(-1)
        joined = (attn.unsqueeze(-1)*value).sum(-2)*(1+query.squeeze(-2).tanh())
        state = self.encode(torch.cat([anchor, joined], -1))
        # Same-prefix interaction. No cross-side or longer-path normalization.
        weights = (state @ state.transpose(-1, -2)/math.sqrt(20)).softmax(-1)
        shared = weights @ state
        return state+self.exchange(torch.cat((state, shared, state*shared), -1))

    def read(self, h, refute, drop=False):
        # Columns 1..9 are *alternatives* after one paid miss, never joint replies.
        pair = h.unsqueeze(-3).expand(*h.shape[:-2], 9, 9, 20)
        paid = pair.transpose(-3, -2)
        status = torch.stack((refute, ~refute), -1).to(h).unsqueeze(-2).expand(*pair.shape[:-1], 2)
        post = pair if drop else pair+self.write(torch.cat((pair, paid, pair*paid, status), -1))
        z = torch.cat([h.unsqueeze(-3), post], -3)
        site = self.source(z).squeeze(-1).masked_fill(~self.legal, -1e4)
        q = self.conditional(z).squeeze(-1).masked_fill(~self.legal, -1e4)
        global_code = (z*self.legal[..., None]).sum(-2)/self.legal.sum(-1)[:, None]
        residual = self.event(global_code).squeeze(-1)
        # First-support logits and an independent event path. No evidence veto.
        local = site.logsumexp(-1)-math.log(9)
        return torch.logaddexp(local, residual), site, q, residual

    def forward(self, raw, geo, refute):
        h = self.observe(raw, geo)
        return (*self.read(h, refute), self.future(h))


def bce(x, y):
    return F.softplus(x)-x*y


def first(proof):
    return proof & ~F.pad(proof[:, :-1], (0, 0, 1, 0))


def loss(model, raw, geo, refute, proof):
    # C5 only. The union of dense support equals penetration, checked independently at scoring.
    hazard, part, q, residual, future = model(raw, geo, refute)
    risk = hazard.logcumsumexp(1)
    site = part.logcumsumexp(1)
    y = proof.any(-1, keepdim=True).double()
    event = bce(risk, y)
    local = bce(part, first(proof).unsqueeze(2))
    cond = bce(q, proof.unsqueeze(2))
    valid = model.legal
    term = ((local+cond*y[..., None])*valid).sum(-1)/valid.sum(-1)
    set_loss = site.logsumexp(-1)-site.masked_fill(~proof.unsqueeze(2), -1e4).logsumexp(-1)
    total = event+term+.15*y*set_loss
    # Negative branches are meaningful only if that tile lacks proof through this prefix.
    use = ~proof
    update = (total[..., 1:]*use).sum(-1)/use.sum(-1).clamp_min(1)
    base = total[..., 0].mean()+update.sum()/use.any(-1).sum().clamp_min(1)
    # Predict terminal support, support gained at the next prefix and sole terminal source.
    if model.mode != 'no_future':
        later = proof[:, -1:].expand_as(proof)
        novel = F.pad(proof[:, 1:] & ~proof[:, :-1], (0, 0, 0, 1))
        sole = later & (later.sum(-1, keepdim=True) == 1)
        target = torch.stack((later, novel, sole), -1)
        base = base + .6*bce(future[:, :-1], target[:, :-1]).mean()
    return base
