"""A shared reader for raw HY observations, proposed paths and paid queries.

h: [history, source, stream, channel]. A stream can be a block or a
registered revisit. index and geometry have explicit action and address axes.
segment: four coordinates per address. No target or measured response in forward.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Reader(nn.Module):
    def __init__(self, streams, channels, geometry, width=24, mode="H"):
        super().__init__()
        if mode not in ("H", "geo", "local", "B33"):
            raise ValueError(mode)
        self.mode = mode
        self.streams = nn.ModuleList(nn.Linear(channels, width) for _ in range(streams))
        self.register_buffer("centre", torch.zeros(streams, channels))
        self.register_buffer("scale", torch.ones(streams, 1))
        self.visual = nn.Sequential(nn.Linear(width*(2*streams-1), width), nn.SiLU())
        self.site = nn.Linear(geometry+4, width)
        self.move = nn.Linear(5, width)
        self.norm = nn.LayerNorm(width)
        self.send = nn.Linear(width, 4)
        self.merge = nn.Sequential(nn.Linear(3*width, width), nn.SiLU(), nn.Linear(width, width))
        self.witness = nn.Linear(width, 1)
        self.revisit = nn.Sequential(nn.Linear(3*width, width), nn.SiLU(), nn.Linear(width, 1))
        self.risk = nn.Sequential(nn.Linear(6*width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, h, index, geo, segment, moves, mask):
        # Each token is projected once. Gradients from both tasks reach the projection.
        x = (h-self.centre)/self.scale
        if self.mode == "geo":
            x = torch.zeros_like(x)
        if self.mode == "B33":
            x = torch.cat((torch.zeros_like(x[..., :-1, :]), x[..., -1:, :]), -2)
        z = [layer(x[..., i, :]) for i, layer in enumerate(self.streams)]
        vis = self.visual(torch.cat(z+[b-a for a, b in zip(z, z[1:])], -1))
        v = vis[torch.arange(len(vis), device=h.device)[:, None, None], index]
        length = moves.norm(dim=-1, keepdim=True)
        action = self.move(torch.cat([moves, length, moves/length.clamp_min(1.e-10)], -1))
        local = self.norm(self.site(torch.cat((geo, segment), -1)) + v + action.unsqueeze(-2))
        # Four soft, non-exclusive trajectory segments. An empty segment supplies no fact.
        weight = (self.send(local)+torch.log(.01+segment)).masked_fill(~mask[..., None], -1e6)
        weights = weight.softmax(-2)*mask[..., None]
        slots = weights.transpose(-1, -2) @ local
        if self.mode == "local":
            state = local
        else:
            linked = (.01+segment)/(.04+segment.sum(-1, keepdim=True))
            context = linked @ slots
            state = local+self.merge(torch.cat([local, context, local*context], -1))
        # No positive-address requirement for an alarm and no alarm gate for an address.
        mean = (state*mask[..., None]).sum(-2)/mask.sum(-1, keepdim=True).clamp_min(1)
        relations = weights.transpose(-1, -2) @ state
        risk = self.risk(torch.cat((action, mean, relations.flatten(-2)), -1)).squeeze(-1)
        return risk, self.witness(state).squeeze(-1), state

    def conditional(self, first, state, missed):
        """Only verified local non-hits may enter missed. Occlusion supplies no update."""
        if self.mode == "local":
            return first
        count = missed.sum(-1, keepdim=True)
        past = (state*missed[..., None]).sum(-2, keepdim=True)/count[..., None].clamp_min(1)
        diff = state-past
        delta = self.revisit(torch.cat((state, diff, past*state), -1)).squeeze(-1)
        return first+delta*(count > 0)


def rank(model, first, state, mask, k, adaptive=True):
    """Precommit the all-previous-misses sequence. Stop interpreting after a proof."""
    used = torch.zeros_like(mask)
    order = []
    for step in range(k):
        score = model.conditional(first, state, used) if step and adaptive else first
        if not torch.isfinite(score).all():
            raise FloatingPointError("nonfinite conditional scores")
        can = mask & ~used
        ix = score.masked_fill(~can, -torch.inf).argmax(-1, keepdim=True)
        order.append(torch.where(can.any(-1, keepdim=True), ix, -1))
        used = used.scatter(-1, ix, True)
    return torch.cat(order, -1)


def address_loss(score, target, mask):
    """Joint calibration and set likelihood, allowing several correct addresses."""
    valid = mask.any(-1)
    yes = target & mask
    has = yes.any(-1)
    full = score.masked_fill(~mask, -1e6)
    logits = score.masked_fill(~yes, -1e6)
    sets = full.logsumexp(-1)-logits.logsumexp(-1)
    err = F.softplus(score)-target.to(score.dtype)*score
    row = (err*mask).sum(-1)/mask.sum(-1).clamp_min(1)
    return (row*valid).sum()/valid.sum().clamp_min(1) + .12*(sets*has).sum()/has.sum().clamp_min(1)


def objective(model, inputs, y, proof, group_size, step):
    risk, first, state = model(**inputs)
    valid = y >= 0
    cost = ((F.softplus(risk)-risk*y)*valid).sum()/valid.sum().clamp_min(1)
    lengths = inputs["moves"].norm(dim=-1)
    same = torch.isclose(lengths.unsqueeze(2), lengths.unsqueeze(1), atol=1e-9, rtol=1e-9)

    def contrast(r, t, ok):
        positive = (t[..., None] == 1) & (t.unsqueeze(-2) == 0) & ok
        diff = r.unsqueeze(-2)-r[..., None]
        return (F.softplus(diff)*positive).sum()/positive.sum().clamp_min(1)

    within = contrast(risk, y, same)
    def grouped(t):
        return t.reshape(-1, group_size, t.shape[1]).transpose(1, 2)
    across = contrast(grouped(risk), grouped(y), True)
    eligible = inputs["mask"] & valid[..., None]
    loss = address_loss(first, proof, eligible)
    if model.mode != "local":
        # Prefix from the current model, no oracle search. A positive resolves this target.
        with torch.no_grad():
            used = torch.zeros_like(eligible)
            for _ in range(1+step % 3):
                value = model.conditional(first, state, used)
                free = eligible & ~used
                ix = value.masked_fill(~free, -torch.inf).argmax(-1, keepdim=True)
                used = used.scatter(-1, ix, True) & eligible
            remaining = eligible & ~used & ~(used & proof).any(-1, keepdim=True)
        loss = .5*(loss+address_loss(model.conditional(first, state, used), proof, remaining))
    return cost+.15*(within+across)+.65*loss, torch.stack([cost, within, across, loss]).detach()
