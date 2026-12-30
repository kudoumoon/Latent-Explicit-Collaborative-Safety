"""M2. Learn a distribution over source states, with spatially addressable terms."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68F_relations.model import mean_masked
from experiments.E4_68G_relations.transport import paired

ARMS = ('bound', 'geometry', 'global', 'unbound', 'union', 'independent', 'nochange')


def state_logprob(fixed, conditional):
    """P(F), P(A | F=0), P(A | F=1). Class order 00, 10, 01, 11."""
    fx = torch.stack((F.logsigmoid(-fixed), F.logsigmoid(fixed)), -1)
    return torch.cat((fx+F.logsigmoid(-conditional), fx+F.logsigmoid(conditional)), -1)


def statistics(logp):
    # Pairwise log-odds avoid subtracting a probability from one during training.
    union = torch.logsumexp(logp[..., 1:], -1) - logp[..., 0]
    active = torch.logsumexp(logp[..., 2:], -1) - torch.logsumexp(logp[..., :2], -1)
    return union, active


class SourceRelation(nn.Module):
    """Action queries shared across visible proposals and typed hazard scores.

    The fixed marginal only sees the current measured geometry. Its invariance
    under a paired-history intervention is architectural, never a learned claim.
    """
    def __init__(self, arm, channels=6144, width=24):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.width = width
        self.hy = nn.Sequential(nn.Linear(channels, width, bias=False), nn.LayerNorm(width))
        self.context = nn.Sequential(nn.Linear(17+3*width, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.LayerNorm(width))
        self.query = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width*5))
        self.offset = nn.Linear(width, 5)
        self.spatial = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 2))
        self.static = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 1))
        self.state = nn.Sequential(nn.Linear(4+4+2+2, 16), nn.SiLU(), nn.Linear(16, 2))

    def forward(self, hidden, inputs):
        obs, command, bias, arrival, g, sphere, motion, index, weight = inputs
        b, t, n, _ = obs.shape
        a = command.size(1)
        if self.arm == 'geometry':
            local = obs.new_zeros((b, t, n, self.width))
        else:
            local = self.hy(hidden)
            if self.arm == 'global':
                local = local.mean(2, keepdim=True).expand(-1, -1, n, -1)
        m, d, mass = paired(local, index, weight)
        tokens = self.context(torch.cat((obs, mass, m, d, d.abs()), -1)).flatten(1, 2)
        q = self.query(command).reshape(b, a*5, self.width)
        raw = torch.bmm(q, tokens.transpose(1, 2)).view(b, a, 5, t*n) / self.width**.5
        layers = raw + self.offset(tokens).transpose(1, 2)[:, None]
        address, clock, value, interaction, priority = layers.unbind(2)
        site = bias + address + clock*(arrival-.5)
        # The active terms are log moments under a nominated physical source.
        # Unbound keeps the same address law and marginal values, breaks the pairing.
        votes = torch.stack((value, interaction), 2)
        if self.arm == 'unbound':
            votes = votes.view(b, a, 2, t, n).roll(n//2, -1).flatten(-2)
        loc = site.log_softmax(-1).unsqueeze(2)
        summary = torch.logsumexp(loc + votes, -1)
        peak = motion.amax(-1)
        last = site[..., -n:]
        spatial = self.spatial(torch.cat((motion, last[:, :, None]), 2).transpose(2, 3))
        support = torch.logsumexp(last.log_softmax(-1).unsqueeze(-1)+spatial, -2)
        conditional = self.state(torch.cat((command, peak, support, summary), -1)) + summary
        if self.arm == 'independent':
            conditional = conditional[..., :1].expand_as(conditional)
        # A measured point is neither a collision certificate nor a free-space proof.
        fixed_inputs = torch.cat((command, g[..., None].clamp(-8, 1), sphere[..., None],
                                  bias[..., -n:].amax(-1, keepdim=True)), -1)
        fixed = g + self.static(fixed_inputs).squeeze(-1)
        logp = state_logprob(fixed, conditional)
        risk, active = statistics(logp)
        return dict(logp=logp, risk=risk, active=active, site=site, fixed=fixed,
                    point=(value+priority)[..., -n:])


def comparisons(score, labels):
    """Within event, compare the changing action with eligible unchanged actions."""
    s = score.view(-1, 3, score.size(1))
    y = labels.reshape_as(s)
    gap = s[:, :, None]-s[:, None, :]
    dy = y[:, :, None]-y[:, None, :]
    stable = dy == 0
    ref = (gap * stable).sum(-1, keepdim=True)/stable.sum(-1, keepdim=True).clamp_min(1)
    return mean_masked(F.softplus(-gap) + F.softplus(ref-gap), dy > 0)


def objective(out, labels, arm):
    y, support, point, code = labels
    r = out['risk']
    union = F.binary_cross_entropy_with_logits(r, y)
    joint = F.nll_loss(out['logp'].flatten(0, 1), code.flatten())
    pairs = mean_masked(F.softplus(r[:, None]-r[:, :, None]), y[:, :, None] > y[:, None])
    swap = comparisons(r, y)
    activity = comparisons(out['active'], (code//2).float())
    # Marginalize over all valid first-touch proxy addresses. Unobserved is unlabelled.
    pos = support.flatten(2)
    scores = out['site'].log_softmax(-1)
    source = mean_masked(-torch.logsumexp(scores.masked_fill(~pos, -1.e4), -1), pos.any(-1))
    local = .5*(mean_masked(F.softplus(-out['point']), point == 1)
                + mean_masked(F.softplus(out['point']), point == 0))
    risk = union if arm == 'union' else .5*(joint + union)
    contrast = swap if arm in ('union', 'nochange') else .5*(swap + activity)
    total = risk + .25*pairs + .18*contrast + .12*source + .35*local
    return total, torch.stack((union, joint, pairs, swap, activity, source, local)).detach()
