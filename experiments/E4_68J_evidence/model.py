"""J1. Factorize the risk reader and the physical constraints on its local votes."""
from typing import NamedTuple

import torch
from torch.nn import functional as F

from experiments.E4_68F_relations.model import mean_masked
from experiments.E4_68G_relations.model import Event, loss
from experiments.E4_68G_relations.transport import paired


class Design(NamedTuple):
    marginal: bool
    supervise: bool
    content: str = 'local'


ARMS = {'replay': Design(False, False), 'reader': Design(True, False),
        'binding': Design(False, True), 'joint': Design(True, True),
        'geometry': Design(True, True, 'geometry'), 'global': Design(True, True, 'global')}


def marginal(site, vote):
    """Log odds of the mixture, not independent probabilities of collision."""
    return (torch.logsumexp(site + F.logsigmoid(vote), -1)
            - torch.logsumexp(site + F.logsigmoid(-vote), -1))


def grounding(v, truth, y):
    """Signed local support. No path-level counterevidence inferred from a clear point."""
    pos, neg = truth == 1, truth == 0
    absolute = .5 * (mean_masked(F.softplus(-v), pos) + mean_masked(F.softplus(v), neg))
    same_history = pos[:, :, None] & neg[:, None]
    action = mean_masked(F.softplus(v[:, None] - v[:, :, None]), same_history)
    u = v.reshape(-1, 3, *v.shape[1:])
    p = truth.reshape_as(u)
    a = y.reshape(-1, 3, y.shape[1])
    # Exclude pairs already trained by G4.contrast (positive global risk change).
    same_action = ((p[:, :, None] == 1) & (p[:, None] == 0)
                   & (a[:, :, None, :, None] <= a[:, None, :, :, None]))
    history = mean_masked(F.softplus(u[:, None] - u[:, :, None]), same_action)
    return torch.stack((absolute, action, history)), torch.stack(
        [mask.sum() for mask in (pos, neg, same_history, same_action)])


def objective(outputs, labels, design):
    total, parts = loss(outputs[:6], labels, 'early')
    terms, counts = grounding(outputs[5], labels[2], labels[0])
    if design.supervise:
        total = total + .35 * terms.mean()
    return total, torch.cat([parts, terms.detach(), counts.float()])


class Evidence(Event):
    """G4 parameterization, also for the control that does not use the pool weights."""
    def __init__(self, design, channels=6144, width=12):
        super().__init__('early', channels, width)
        self.design = design

    def read(self, site, vote):
        if self.design.marginal:
            return marginal(site, vote)
        q = site.softmax(-1)
        avg = (q * vote).sum(-1)
        dispersion = (q * (vote - avg.unsqueeze(-1)).square()).sum(-1)
        return self.pool(torch.stack((avg, dispersion), -1)).squeeze(-1)

    def forward(self, h, inputs):
        obs, act, penalty, when, g, index, weight = inputs
        b, t, n = obs.shape[:3]
        a = act.size(1)
        if self.design.content == 'geometry':
            local = obs.new_zeros(b, t, n, 3*self.width)
        elif self.design.content == 'global':
            local = self.projection(h.mean(2, keepdim=True)).expand(-1, -1, n, -1)
        else:
            local = self.projection(h)
        m, diff, mass = paired(local, index, weight)
        basis = torch.cat([v.reshape(b, t*n, 3, self.width) for v in (m, diff)], -1)
        base = self.visible(torch.cat((obs, mass), -1)).flatten(1, 2)
        context = (base[:, None] + self.command(act)[:, :, None]
                   + self.arrival((when-.5).unsqueeze(-1)))
        latent = self.combine(basis, act, context)
        address, vote, time, _ = self.fields(latent).unbind(-1)
        site = penalty + address + time*(when-.5)
        event = self.read(site, vote)
        bg = self.background(torch.cat((act, base.mean(1)[:, None].expand(-1, a, -1)), -1))
        risk = bg.squeeze(-1) + event + g
        point = site[:, :, -n:] + vote[:, :, -n:]
        replies = self.reply(latent[:, :, -n:, :])
        local_g = (penalty[:, :, -n:] + .199/.24)*1.2
        response = replies + torch.stack((local_g, penalty[:, :, -n:], local_g*0.,
                                          g.unsqueeze(-1).expand_as(local_g)), -1)
        return (risk, site.view(b, a, t, n), point, response, event, vote[:, :, -n:],
                vote, basis)
