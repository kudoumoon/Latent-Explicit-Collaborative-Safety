"""Shared linear local responses and two queries on the same frozen history."""
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.E4_67C2_local.run import check
from experiments.E4_67C2_local.geometry import addresses

SEED = 4674
HELD = (12, 13, 14, 15, 26, 27, 28, 29)
FIT = ('joint', 'risk', 'shuffle', 'full', 'geometry', 'vae', 'command',
       'risk_hold', 'joint_hold')


def weights(groups, counts):
    hist = Counter(g for g, n in zip(groups, counts, strict=True) if n)
    check(len(hist) > 0, 'no supervision')
    return np.concatenate([np.full(n, 1/(len(hist)*hist[g]*n)) for g, n in
                           zip(groups, counts, strict=True) if n])


def features(data):
    weights4, g = addresses(data['K'], data['poses'], data['moves'])
    m = data['moves']
    cmd = np.column_stack((m, np.linalg.norm(m, axis=1), np.ones(len(m))))
    return weights4.reshape(34, len(g), 8, 10).sum(3, dtype=np.int16), g, cmd


def normalized(raw, groups):
    output = {}
    w = weights(groups, [len(a['G']) for a in raw])
    for key in ('H', 'V', 'G'):
        v = np.vstack([a[key] for a in raw])
        check(len(v) == len(w), 'weight size')
        mu = w @ v
        v -= mu
        scale = np.sqrt(w @ np.einsum('ij,ij->i', v, v))
        check(scale > 0, 'constant channel')
        output[key] = torch.from_numpy(v/scale)
        output[key+'_mu'] = torch.from_numpy(mu)
        output[key+'_scale'] = torch.tensor(scale, dtype=torch.float64)
    return output


def coordinates(d):
    act, loc = np.nonzero(d.sum(2))
    width = np.bincount(act, minlength=len(d))
    check(np.all(width > 0), 'no projected address')
    q = d[act, loc].astype(float)
    count = q.sum(1)
    return (torch.from_numpy(act), torch.from_numpy(loc), torch.from_numpy(q/count[:, None]),
            torch.from_numpy(np.log(count/320)), torch.from_numpy(width))


def norm_pools(scores, act, size):
    peak = torch.full((len(size),), -torch.inf, dtype=scores.dtype)
    peak.scatter_reduce_(0, act, scores.detach(), reduce='amax')
    mass = torch.zeros_like(peak).index_add_(0, act, (scores-peak[act]).exp())
    norm = peak+mass.log()
    return norm-size.double().log(), scores-norm[act]


def design(rows, groups, hold):
    rng = np.random.default_rng(SEED)
    out = {k: [] for k in ('a', 'cell', 'q', 'offset', 'width', 'cmd', 'truth', 'pos', 'perm')}
    n_actions, n_local, positive_counts = [], [], []
    ac = nc = ne = 0
    for r in rows:
        use = [j for j in range(34) if j != 1 and not (hold and j in HELD)]
        a, loc, q, offset, width = coordinates(r['d'][use])
        positive = r['y']['count'][use][a.numpy(), loc.numpy()] > 0
        pos = np.flatnonzero(positive)
        nums = np.bincount(a.numpy()[pos], minlength=len(use))
        shuffled = np.zeros_like(positive)
        start = 0
        for n, length in zip(nums, width.tolist(), strict=True):
            if n:
                shuffled[start+rng.permutation(length)[:n]] = True
                positive_counts.append(n)
            start += length
        check(start == len(positive), 'index extent')
        for k, x in zip(out, (a+ac, loc+nc, q, offset, width, torch.from_numpy(r['cmd'][use]),
                     torch.from_numpy((r['y']['labels'][use] == 'BLOCK').astype(float)),
                     torch.from_numpy(pos+ne), torch.from_numpy(np.flatnonzero(shuffled)+ne)),
                     strict=True):
            out[k].append(x)
        n_actions.append(len(use))
        n_local.append(int((nums > 0).sum()))
        ac += len(use)
        nc += len(r['G'])
        ne += len(a)
    out = {k: torch.cat(v) for k, v in out.items()}
    out['wr'] = torch.from_numpy(weights(groups, n_actions))
    out['we'] = torch.from_numpy(np.repeat(weights(groups, n_local)/positive_counts, positive_counts))
    out['entropy'] = torch.from_numpy(np.repeat(np.log(positive_counts), positive_counts))
    out['counts'] = [ac, sum(n_local), len(out['pos'])]
    check(torch.equal(out['a'][out['perm']], out['a'][out['pos']]), 'shuffle marginal')
    return out


def fit_model(name, x, d, pairs):
    cmd = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    params = [cmd]
    channels = ('G',) if name == 'geometry' else ('V', 'G') if name == 'vae' else ('H', 'G')
    maps = {}
    if name != 'command':
        for channel in channels:
            maps[channel] = torch.zeros((x[channel].shape[1], 8), dtype=torch.float64,
                                        requires_grad=True)
        params.extend(maps.values())
    if name == 'full':
        decoder = torch.randn(8, x['H'].shape[1], generator=torch.Generator().manual_seed(SEED),
                              dtype=torch.float64).div_(x['H'].shape[1]**.5).requires_grad_()
        params.append(decoder)
        src, dst, wt = pairs
        y = x['H'][dst]
    opt = torch.optim.Adam(params, lr=.03)
    losses = []
    for step in range(80):
        opt.zero_grad()
        logits = d['cmd'] @ cmd
        aux = torch.zeros((), dtype=torch.float64)
        if maps:
            z = sum(x[k] @ w for k, w in maps.items())
            s = (z[d['cell']]*d['q']).sum(1)+d['offset']
            pooled, logp = norm_pools(s, d['a'], d['width'])
            logits = logits+pooled
            if name == 'full':
                # Expand the square without allocating a row-by-2048 prediction tensor.
                proj = z[src]
                aux = (wt*((proj*(proj @ (decoder @ decoder.T))).sum(1)
                       - 2*(proj*(y @ decoder.T)).sum(1) + (y*y).sum(1))).sum()
            elif not name.startswith('risk'):
                index = d['perm' if name == 'shuffle' else 'pos']
                aux = -(d['we']*(logp[index]+d['entropy'])).sum()
        risk = d['wr'] @ F.binary_cross_entropy_with_logits(logits, d['truth'], reduction='none')
        loss = risk+aux+.0001*sum((p*p).sum() for p in params)
        check(bool(torch.isfinite(loss)), 'nonfinite objective')
        losses.append([step+1, risk.item(), aux.item(), loss.item()])
        loss.backward()
        opt.step()
    state = dict(maps, cmd=cmd)
    if name == 'full':
        state['decoder'] = decoder
    return {k: p.detach().numpy().copy() for k, p in state.items()}, losses


def predict(model, x, d, cmd):
    """Dense for replay. Index 1 is a separately counted STOP, excluded from scoring."""
    use = np.arange(34) != 1
    r = cmd @ model['cmd']
    vals = np.full(d.shape[:2], -np.inf)
    if len(model) > 1:
        z = sum(x[k] @ model[k] for k in ('G', 'H', 'V') if k in model)
        width = d.sum(2)
        mask = width > 0
        check(mask[use].any(1).all() and not mask[1].any(), 'query mask')
        dot = np.einsum('ajb,jb->aj', d, z)
        vals[mask] = dot[mask]/width[mask]+np.log(width[mask]/320)
        r[use] += np.logaddexp.reduce(vals[use], 1)-np.log(mask[use].sum(1))
    r[1] = np.nan
    check(np.isfinite(r[use]).all(), 'risk')
    return r, vals
