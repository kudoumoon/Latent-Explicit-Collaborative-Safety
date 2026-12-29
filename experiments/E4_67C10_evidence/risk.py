"""C10-B. Numerical training and per-query prediction. No roster or references."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from experiments.E4_67C9_motion.design import actions, scale
from wms.safemove import require


SEEDS = (453, 6761, 1009)
STEPS = 150
METHODS = ('last', 'physical', 'template', 'global', 'shift', 'Z', 'raw', 'motion', 'H')
OBJECTIVES = ('brier', 'paired')


@dataclass(frozen=True)
class Comparisons:
    left: torch.Tensor
    right: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor


def comparisons(y, triads, lengths):
    """All three train branch pairs. No conditioning on a label reversal."""
    require(y.ndim == 2 and np.isin(y, [-1, 0, 1]).all()
            and triads.shape == (len(y)//3, 3)
            and np.array_equal(np.sort(triads.ravel()), np.arange(len(y)))
            and lengths.shape == y.shape and np.isfinite(lengths).all()
            and np.all(lengths >= 0) and not ((lengths == 0) & (y >= 0)).any(),
            'paired supervision')
    r, c = np.triu_indices(3, 1)
    i, j = triads[:, r].ravel(), triads[:, c].ravel()
    require(np.array_equal(lengths[i], lengths[j]), 'unaligned candidates')
    group, act = np.nonzero((y[i] >= 0) & (y[j] >= 0))
    left, right = i[group]*y.shape[1]+act, j[group]*y.shape[1]+act
    equal = np.isclose(lengths[i, :, None], lengths[i, None, :], atol=1e-9, rtol=1e-9)
    present = np.full((len(i), y.shape[1]), -1, dtype=np.int64)
    present[group, act] = np.arange(len(group))
    t, u, v = np.nonzero(np.triu(equal, 1) & (present[:, :, None] >= 0)
                         & (present[:, None, :] >= 0))
    require(len(t) > 0, 'no comparable rectangles')
    return Comparisons(*[torch.from_numpy(v) for v in
                         (left, right, present[t, u], present[t, v])])


def components(residual, valid, edges):
    e = residual.reshape(-1)
    d = e[edges.left]-e[edges.right]
    return torch.stack((residual[valid].square().mean(), d.square().mean()/2,
                        (d[edges.a]-d[edges.b]).square().mean()/4))


def train_basis(raw, n, substitute=None):
    """Train-only span. Preserve every inner product against the training set."""
    if substitute is None:
        substitute = raw
    x, alt = scale(raw, n, replacement=substitute)
    q, _ = np.linalg.qr(x[:n].T, mode='reduced')
    require(np.allclose(x[:n] @ q @ q.T, x[:n], rtol=1e-8, atol=1e-10), 'training span')
    def padded(a):
        val = a @ q
        return np.pad(val, ((0, 0), (0, n-val.shape[1])))
    return padded(x), padded(alt)


def design(geo, ext, rgb, n):
    """Fixed observed kinematics, mask, query and content blocks."""
    a = scale(actions(geo['actions'])[0], n, per_column=True)/np.sqrt(7.)
    k = np.stack((geo['velocity'], geo['accel']), axis=-1)
    require(not np.isinf(k).any(), 'invalid overlap')
    present = np.isfinite(k)
    # An absent extrapolation contributes a missing indicator, never a verdict.
    terms = np.concatenate((np.where(present, np.tanh(k/.20), 0.), ~present), axis=-1)
    local = scale(geo['local'], n)
    frame = scale(geo['last'], n)
    pad = local.shape[-1]-frame.shape[-1]
    first = np.concatenate((a, np.pad(frame, ((0, 0), (0, 0), (0, pad))),
                            np.zeros_like(terms)), axis=-1)
    physical = np.concatenate((a, local, terms), axis=-1)
    address = scale(ext['address'], n)
    empty = np.zeros((len(a), n), dtype=np.float64)
    yield 'last', first, np.concatenate((np.zeros_like(address), empty), axis=1), None
    yield 'physical', physical, np.concatenate((address, empty), axis=1), None
    for key, raw in (('template', ext['template_local']), ('global', ext['H_global']),
                     ('shift', ext['H_shift']), ('Z', ext['Z_local']),
                     ('raw', rgb['B_raw_local']), ('motion', rgb['B_motion_local']),
                     ('H', ext['H_local'])):
        x, swap = train_basis(raw, n, ext['H_shift'] if key == 'H' else None)
        alt = np.concatenate((address, swap), axis=1) if key == 'H' else None
        yield key, physical, np.concatenate((address, x), axis=1), alt


class Head(nn.Module):
    """One risk logit per action. The history stream is shared only within a row."""

    def __init__(self, dim_q, dim_h, width=24):
        super().__init__()
        self.wq = nn.Parameter(torch.randn(dim_q, width, dtype=torch.float64)*.5)
        self.wh = nn.Parameter(torch.randn(dim_h, width, dtype=torch.float64)*.5)
        self.output = nn.Linear(3*width, 1, dtype=torch.float64)
        nn.init.constant_(self.output.bias, -2.)

    def forward(self, query, history):
        q = torch.tanh(query @ self.wq)
        h = torch.tanh(history @ self.wh)[:, None].expand_as(q)
        return self.output(torch.cat((q, h, q*h), dim=-1)).squeeze(-1)


def fit(query, history, alt, y, edges, seed, objective, *, steps=STEPS):
    require(objective in OBJECTIVES and np.isfinite(query).all() and np.isfinite(history).all()
            and (alt is None or np.isfinite(alt).all()) and steps > 0, 'invalid training input')
    torch.manual_seed(seed)
    model = Head(query.shape[-1], history.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.01)
    n = len(y)
    x, h, truth = [torch.as_tensor(v, dtype=torch.float64) for v in (query, history, y)]
    valid = truth >= 0
    curve = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        p = torch.sigmoid(model(x[:n], h[:n]))
        parts = components(p-truth, valid, edges)
        loss = parts[0] if objective == 'brier' else parts.sum()
        curve.append(parts.detach().numpy())
        loss.backward()
        opt.step()

    with torch.no_grad():
        s = model(x[n:], h[n:])
        reverse = model(x[n:].flip(1), h[n:]).flip(1)
        single = model(x[n:n+1, :1], h[n:n+1])
        require(torch.allclose(s, reverse, atol=1e-10, rtol=0)
                and torch.allclose(s[:1, :1], single, atol=1e-10, rtol=0), 'action dependence')
        pred = {'': s.numpy()}
        if alt is not None:
            pred['_replace'] = model(x[n:], torch.from_numpy(alt[n:])).numpy()
    require(np.isfinite(curve).all() and all(np.isfinite(s).all() for s in pred.values()),
            'nonfinite fit')
    return pred, np.stack(curve), {k: v.numpy() for k, v in model.state_dict().items()}
