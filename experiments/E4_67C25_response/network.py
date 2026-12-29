"""Movement-conditioned HY channels and conditional physical evidence.

The caller supplies a single snapshot per history. Candidate axes never interact
during inference. Pooling of raw H over space is inherited from its source bank.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Response(nn.Module):
    def __init__(self, streams, channels, geometry, mode, width=32, rank=4):
        super().__init__()
        if channels % width or mode not in ('early', 'late', 'geo'):
            raise ValueError('channel groups or mode')
        self.mode = mode
        self.width = width
        self.register_buffer('centre', torch.zeros(streams, channels))
        self.register_buffer('scale', torch.ones(streams, 1))
        self.projection = nn.ModuleList(nn.Linear(channels, width) for _ in range(streams))
        self.motion = nn.Linear(5, width)
        self.context = nn.Linear(geometry+8, width)
        self.gate = nn.Linear(width, rank)
        self.basis = nn.Parameter(torch.randn(streams, rank, width)*.25)
        self.visual = nn.Linear(width*(2*streams-1), width)
        self.norm = nn.LayerNorm(width)
        self.send = nn.Linear(width, 4)
        self.receive = nn.Sequential(nn.Linear(3*width, width), nn.SiLU(),
                                     nn.Linear(width, width))
        self.risk = nn.Sequential(nn.Linear(6*width, width), nn.SiLU(), nn.Linear(width, 1))
        self.site = nn.Linear(width, 1)
        self.update = nn.Sequential(nn.Linear(3*width, width), nn.SiLU(),
                                    nn.Linear(width, width))
        self.correct = nn.Linear(width, 1)
        if mode == 'geo':
            for mod in (self.visual, self.projection, self.gate):
                mod.requires_grad_(False)
            self.basis.requires_grad_(False)

    def project(self, x, index, coefficients):
        """Compute W diag(g) x or diag(g) W x without copying all 2048 channels per action."""
        bank = torch.arange(len(x), device=x.device)[:, None, None]
        parts = []
        for j, layer in enumerate(self.projection):
            v = x[:, :, j]
            w = layer.weight
            base = F.linear(v, w)[bank, index]
            if self.mode == 'early':
                # g = 1 + alpha @ U. Grouped modulation commutes with gathering, not with W.
                u = self.basis[j].repeat_interleave(v.shape[-1]//self.width, dim=1)
                kernels = (u[:, None, :]*w[None]).flatten(0, 1)
                interaction = F.linear(v, kernels).unflatten(-1, (-1, self.width))
                delta = (interaction[bank, index]*coefficients[..., None]).sum(-2)
            else:
                delta = base*(coefficients @ self.basis[j])
            parts.append(base+delta+layer.bias)
        return torch.cat(parts+[b-a for a, b in zip(parts, parts[1:])], -1)

    def forward(self, h, index, geo, segment, moves, mask, off=False):
        norm = moves.norm(dim=-1, keepdim=True)
        action = self.motion(torch.cat([moves, norm, moves/norm.clamp_min(1e-12)], -1))
        coverage = (segment*mask[..., None]).amax(-2, keepdim=True)
        gap = (1-coverage).expand_as(segment)
        spatial = self.context(torch.cat((geo, segment, gap), -1))+action.unsqueeze(-2)
        if self.mode == 'geo':
            local = self.norm(spatial)
        else:
            alpha = torch.tanh(self.gate(F.silu(spatial)))*.5
            if off:
                alpha = torch.zeros_like(alpha)
            x = (h-self.centre)/self.scale
            local = self.norm(spatial+self.visual(self.project(x, index, alpha)))
        weight = (self.send(local)+(.01+segment).log()).masked_fill(~mask[..., None], -1e6)
        weight = weight.softmax(-2)*mask[..., None]
        context = F.normalize(.01+segment, p=1, dim=-1) @ (weight.transpose(-1, -2) @ local)
        state = local+self.receive(torch.cat((local, context, local*context), -1))
        mean = (state*mask[..., None]).sum(-2)/mask.sum(-1, keepdim=True).clamp_min(1)
        all_segments = (weight.transpose(-1, -2) @ state).flatten(-2)
        r = self.risk(torch.cat((action, mean, all_segments), -1)).squeeze(-1)
        return r, self.site(state).squeeze(-1), state

    def conditional(self, q, state, missed):
        """Logits of per-address proof given danger and the set of checked misses."""
        n = missed.sum(-1, keepdim=True)
        past = (state*missed[..., None]).sum(-2, keepdim=True)/n.clamp_min(1)[..., None]
        delta = self.update(torch.cat((state, state-past, state*past), -1))
        return q+self.correct(delta).squeeze(-1)*(n > 0)


def posterior(logit, site_logit):
    """Binary valid reply only. A negative cannot by itself authorize an action."""
    return logit-F.softplus(site_logit)


def mean_where(x, valid):
    return (x*valid).sum()/valid.sum().clamp_min(1)


def contrast(r, y, valid):
    pairs = (y.unsqueeze(-1) == 1) & (y.unsqueeze(-2) == 0) & valid
    return mean_where(F.softplus(r.unsqueeze(-2)-r.unsqueeze(-1)), pairs)


def comparisons(r, y, moves, size):
    length = moves.norm(dim=-1)
    equal = torch.isclose(length[..., None], length[:, None], rtol=1e-9, atol=1e-9)
    within = contrast(r, y, equal)

    def group(x):
        return x.reshape(-1, size, x.shape[1])

    rg, yg = group(r), group(y)
    across = contrast(rg.transpose(1, 2), yg.transpose(1, 2), True)
    delta = rg[:, :, None]-rg[:, None]
    change = (yg[:, :, None] == 1) & (yg[:, None] == 0)
    stable = (yg[:, :, None] == 0) & (yg[:, None] == 0)
    pairs = change[..., None] & stable.unsqueeze(-2) & equal[::size, None, None]
    difference = F.softplus(delta.abs().unsqueeze(-2)-delta[..., None])
    return within, across, mean_where(difference, pairs)


def objective(model, inputs, y, proof, size, draw):
    r, q, state = model(**inputs)
    eligible = y >= 0
    valid = inputs['mask'] & eligible[..., None]
    risk = mean_where(F.softplus(r)-y*r, eligible)
    within, across, pair = comparisons(r, y, inputs['moves'], size)
    danger = y == 1
    # Each address is a binary event. Multiple proofs can hold at the same time.
    def supervision(z, mask):
        losses = F.softplus(z)-proof*z
        return mean_where((losses*mask).sum(-1)/mask.sum(-1).clamp_min(1),
                          mask.any(-1) & danger)
    first = supervision(q, valid)
    with torch.no_grad():
        policy = q if draw is None else draw
        pick = policy.masked_fill(~valid, -torch.inf).argmax(-1, keepdim=True)
        seen = torch.zeros_like(valid).scatter_(-1, pick, True) & valid
        missed = seen & ~(seen & proof).any(-1, keepdim=True)
        need = missed.any(-1)
    next_q = model.conditional(q, state, missed)
    second = supervision(next_q, valid & ~seen & need[..., None])
    updated = posterior(r, q.gather(-1, pick).squeeze(-1).detach())
    after = mean_where(F.softplus(updated)-y*updated, need)
    total = risk+.15*(within+across+pair)+.5*(first+second)+.25*after
    terms = torch.stack((risk, within, across, pair, first, second, after)).detach()
    counts = torch.stack((danger.sum(), (need & danger).sum(), need.sum()))
    return total, terms, counts
