"""G. A movement-dependent subspace, a distribution over sources and set-level risk."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68F_relations.model import objective as original_objective, mean_masked
from .transport import paired

MODES = ('early', 'late', 'constant', 'same', 'mass', 'depth', 'noreply', 'sync',
         'separate', 'absolute', 'unbound', 'noprior')


class Event(nn.Module):
    """Three projection bases are evaluated once. Mixing before tanh defines the query."""
    def __init__(self, mode, channels=6144, width=12):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.width = width
        self.projection = nn.Linear(channels, 3*width, bias=False)
        self.gate = nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, 3*width))
        self.visible = nn.Sequential(nn.Linear(17, 32), nn.SiLU(), nn.Linear(32, 2*width))
        self.command = nn.Linear(4, 2*width)
        self.arrival = nn.Linear(1, 2*width, bias=False)
        self.fields = nn.Linear(2*width, 4)
        self.background = nn.Sequential(nn.Linear(4+2*width, 16), nn.SiLU(), nn.Linear(16, 1))
        self.pool = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.pool.weight.copy_(torch.tensor([[1., 0.]]))
        self.reply = nn.Linear(2*width, 4)

    def combine(self, basis, command, context):
        # basis [B, locations, 3, 2W], context [B, A, locations, 2W].
        b, n, k, w = basis.shape
        a = command.size(1)
        gate_input = torch.zeros_like(command) if self.mode == 'constant' else command
        gate = self.gate(gate_input).view(b, a, 3, self.width).softmax(2)
        gate = torch.cat((gate, gate), -1)
        if self.mode == 'late':
            merged = basis.mean(2)[:, None] + context
            return merged.tanh() * (1 + gate[:, :, 0:1] - gate[:, :, 2:3])
        # Contract over experts, without expanding raw HY per action.
        left = gate.permute(0, 3, 1, 2).reshape(b*w, a, k)
        right = basis.permute(0, 3, 2, 1).reshape(b*w, k, n)
        mixed = torch.bmm(left, right).view(b, w, a, n).permute(0, 2, 3, 1)
        return (mixed + context).tanh()

    def forward(self, h, inputs):
        obs, act, penalty, when, g, index, weight = inputs
        b, t, n = obs.shape[:3]
        a = act.shape[1]
        if self.mode == 'depth':
            # No HY, including in alignment, rejection mass or pooled context.
            local = obs.new_zeros((b, t, n, self.width*3))
            index = weight = None
        else:
            local = self.projection(h)
            if self.mode == 'same':
                index = weight = None
            elif self.mode == 'mass':
                at = torch.arange(n, dtype=index.dtype, device=index.device)
                index = torch.where(index >= 0, at[None, None, :, None], -1)
        m, diff, mass = paired(local, index, weight)
        if self.mode == 'absolute':
            diff = diff.abs()
        basis = torch.cat([v.reshape(b, t*n, 3, self.width) for v in (m, diff)], -1)
        base = self.visible(torch.cat((obs, mass), -1)).flatten(1, 2)
        context = (base[:, None] + self.command(act)[:, :, None]
                   + self.arrival((when-.5).unsqueeze(-1)))
        latent = self.combine(basis, act, context)
        address, vote, time, attention = self.fields(latent).unbind(-1)
        site = penalty + address + time*(when-.5)
        # A gated mean and central second moment describe the set. Multiple observations
        # of an identical event are not counted as independent collision probabilities.
        score = (penalty+attention if self.mode == 'separate' else site)
        q = score.softmax(-1)
        avg = (q*vote).sum(-1)
        dispersion = (q*(vote-avg.unsqueeze(-1)).square()).sum(-1)
        event = self.pool(torch.stack((avg, dispersion), -1)).squeeze(-1)
        # A command can warn even when no annotated address exists. The background has
        # access to HY only via frozen link mass. Hold that mass fixed in exchanges.
        background = self.background(torch.cat((act, base.mean(1)[:, None].expand(-1, a, -1)), -1))
        risk = background.squeeze(-1) + event
        if self.mode != 'noprior':
            risk = risk + g
        point = site[:, :, -n:] + vote[:, :, -n:]
        replies = self.reply(latent[:, :, -n:, :])
        # A projected conflict near this centre is a useful, non-oracle logit prior.
        # The body above or below the plane and the material identity remain unknown.
        local_g = (penalty[:, :, -n:]+.199/.24)*1.2
        response = replies + torch.stack((local_g, penalty[:, :, -n:], local_g*0.,
                                          g.unsqueeze(-1).expand_as(local_g)), -1)
        return risk, site.view(b, a, t, n), point, response, event, vote[:, :, -n:]


def contrast(vote, truth, danger):
    """Within one training parent, discriminate local reversals of a measured relation."""
    v = vote.reshape(-1, 3, *vote.shape[1:])
    y = danger.reshape(-1, 3, danger.size(1))
    p = truth.reshape_as(v)
    # These are patch-level constraints, not assumed material point identities.
    mask = ((p[:, :, None] == 1) & (p[:, None] == 0)
            & (y[:, :, None, :, None] > y[:, None, :, :, None]))
    return mean_masked(F.softplus(v[:, None]-v[:, :, None]), mask)


def loss(out, labels, mode):
    risk, site, point, reply, event, vote = out
    y, pos, truth, responses = labels
    base, parts = original_objective((risk, site, point), labels[:3], mode == 'sync')
    physical = F.binary_cross_entropy_with_logits(reply, responses.float())
    paired_vote = contrast(vote, truth, y)
    total = base
    if mode not in ('noreply', 'sync'):
        total = total + .35*physical
    if mode != 'unbound':
        total = total + .18*paired_vote
    return total, torch.cat((parts, torch.stack((physical, paired_vote)).detach()))
