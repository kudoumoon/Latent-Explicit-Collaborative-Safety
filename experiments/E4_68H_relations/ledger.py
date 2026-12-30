"""Local competing hypotheses. A paid observation can close a source, never its peers."""
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as loss

from experiments.E4_68F_relations import relook as r
from experiments.E4_68G_relations.surface_fit import f, PUBLIC, OBSERVATIONS
from experiments.E4_68G_relations.surface_reply import REPLIES
from .interval import _half_distances

ARMS = ('simple', 'depth', 'relation', 'no_aux', 'misbound')
CODES = ('hit', 'refute', 'uncheckable_old', 'residual', 'sync')
FIELDS = ('hit', 'refute', 'unknown', 'drop', 'fresh_old', 'surviving', 'moving')


def purchases(folder, policy):
    meta = json.loads((folder/'done.json').read_bytes())
    path = folder/(policy+'.npz')
    f.check(meta['verified'] == 312 and meta['public'] == PUBLIC and meta['service'] == OBSERVATIONS
            and meta['replies'] == REPLIES and meta['files'][path.name] == f.sha(path), 'H2 bank')
    with np.load(path) as data:
        return {k: data[k] for k in ('ids', 'old', 'now', 'center_flow', *FIELDS)}


def public_geometry(data, ids):
    """Public centres only. No request, reply, dynamic label or parent metadata."""
    feat, mask = [], []
    for z, k, action, address in zip(data['z'], data['k'], data['action'], ids, strict=True):
        basis = r.motion_basis(action)
        y, x = np.divmod(address, 52)
        rays = r.rays(12*x+6, 12*y+6, k, basis)
        q = z[r.FRAMES].reshape(3, -1)[:, address].T.astype(float)
        points = q[..., None]*rays[:, None]
        a = (action @ basis)[:, None, None, :]
        d = _half_distances(points, a)
        ok = np.broadcast_to(q > 0, d.shape)
        # [action, half, ticket, time]
        hm = ok & (d < r.RADIUS-.001)
        dist = np.where(ok, d/r.RADIUS-1, 0.)
        length = np.linalg.norm(a, axis=-1)
        speed = 2.*(points[:, -1]-points[:, 0])
        dynamic = _half_distances(points[:, -1], a[:, 0]-speed)
        dynamic_ok = (q[:, 0]*q[:, 2] > 0)
        now = points[:, -1]
        clocks = np.stack((np.zeros_like(a[:, 0]), .5*a[:, 0], a[:, 0]), axis=1)
        end = np.linalg.norm(now-clocks, axis=-1)/r.RADIUS
        extra = np.stack([np.where(dynamic_ok, dynamic/r.RADIUS-1, 0.),
                          end[:, :2], end[:, 1:], np.broadcast_to(length, dynamic.shape),
                          np.broadcast_to(np.arange(2)[None, :, None], dynamic.shape)], axis=-1)
        feat.append(np.concatenate([dist, ok, hm, extra], -1).swapaxes(1, 2))
        mask.append(hm.swapaxes(1, 2))
    return np.stack(feat).astype(np.float32), np.stack(mask)


class SourceModel(nn.Module):
    """Learn per-address risk on public features with optional forecast supervision."""
    def __init__(self, width):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU())
        self.scores = nn.Linear(24, 6)
        self.expect = nn.Linear(24, len(CODES))

    def forward(self, x):
        state = self.local(x)
        return self.scores(state), self.expect(state)


def support(center, book, paid, operation='local'):
    """Static centre hypotheses, current extra and remaining prior observations.

    Column 0 is the independent learned motion hypothesis. An empty ticket cannot
    delete it. Only the identical old pixel can lose support on columns 1 and 2.
    Unrelated slots remain bit-identical even when evidence conflicts.
    """
    f.check(operation in ('local', 'add', 'withdraw', 'blanket'), 'update type')
    active = paid.expand_as(center[..., 0])
    old = center[..., :2]
    if operation == 'blanket':
        old = old & ~(active & book['refute'])[..., None]
    elif operation != 'add':
        old = old & ~(active[..., None] & book['drop'])
    new = active & (operation != 'withdraw')
    return torch.stack([torch.ones_like(active), old[..., 0], old[..., 1], center[..., 2],
                        new & book['hit'], new & book['fresh_old']], -1)


def reduce(logits, mask):
    return logits.masked_fill(~mask, -torch.inf).amax((-1, -2, -3))


def targets(book, y, proxy, covered):
    residual = (y & ~covered)[:, :, None, None] & ~book['hit'].any(-1, keepdim=True)
    return torch.stack([book['hit'], book['refute'], book['unknown'],
                        residual.expand_as(book['hit']),
                        proxy[..., None].expand_as(book['hit'])], -1).float()


def objective(net, x, center, book, y, proxy, covered, train_reply):
    logits, forecast = net(x)
    buy = torch.ones_like(center[..., 0])
    a = reduce(logits, support(center, book, ~buy))
    b = reduce(logits, support(center, book, buy))
    pre = loss.binary_cross_entropy_with_logits(a, y.float())
    post = loss.binary_cross_entropy_with_logits(b, y.float())
    answer = loss.binary_cross_entropy_with_logits(forecast, targets(book, y, proxy, covered))
    return .5*(pre+post)+(answer if train_reply else 0.), torch.stack([pre, post, answer]).detach()


def coverage(data):
    """Subtract free-centre supports on exactly the two ledger intervals."""
    result = []
    y, x = np.divmod(np.arange(r.PATCHES), 52)
    for z, k, action in zip(data['z'], data['k'], data['action'], strict=True):
        basis = r.motion_basis(action)
        points = z[48].reshape(-1, 1)*r.rays(12*x+6, 12*y+6, k, basis)
        d = _half_distances(points, (action @ basis)[:, None, :])
        result.append(((z[48].ravel() > 0) & (d < r.RADIUS-.001)).any(-1))
    return np.stack(result)
