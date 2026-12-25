"""One frozen feature history, independently callable risk and evidence readers."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C7B_residual.predict import (
    C4, USE, check, index, inputs, raw, read, sha, standard, close, split, save)
from experiments.E4_67C4_safety.head import design, norm_pools, SEED

FITS = ('shared', 'independent', 'tied', 'geometry', 'linear')
ARMS = FITS+('shift', 'no_j', 'c4')
DT = torch.float64


def new_state(kind, x):
    check(kind in FITS, 'arm')
    p = {'cmd': torch.zeros(4, dtype=DT)}
    if kind != 'geometry':
        for name in ('rH', 'eH') if kind == 'independent' else ('H',):
            p[name] = torch.zeros((x['H'].shape[1], 8), dtype=DT)
    for name in ('r',) if kind == 'tied' else ('r', 'e'):
        p[name+'G'] = torch.zeros((x['G'].shape[1], 8), dtype=DT)
        if kind != 'geometry':
            p[name+'gain'] = torch.ones((2, 8), dtype=DT)
    return {k: v.requires_grad_() for k, v in p.items()}


def layers(h):
    v = h.view(-1, 15, 26, 8)
    a = v.mean(1, keepdim=True)+v.mean(2, keepdim=True)-v.mean((1, 2), keepdim=True)
    return a.reshape(-1, 8), (v-a).reshape(-1, 8)


def objective(kind, p, x, d):
    shared = layers(x['H'] @ p['H']) if 'H' in p else None

    def scores(side):
        value = x['G'] @ p[side+'G']
        residual = None
        if kind != 'geometry':
            a, r = shared if shared is not None else layers(x['H'] @ p[side+'H'])
            ga, gr = p[side+'gain']
            value = value+ga*a
            residual = gr*r
            if side != 'r' or kind != 'linear':
                value = value+residual
        s = (value[d['cell']]*d['q']).sum(1)+d['offset']
        pooled, logp = norm_pools(s, d['a'], d['width'])
        if side == 'r' and kind == 'linear':
            dr = (residual[d['cell']]*d['q']).sum(1)
            pooled = pooled.index_add(0, d['a'], logp.exp()*dr)
        return pooled, logp

    pooled, logp = scores('r')
    if kind != 'tied':
        _, logp = scores('e')
    risk = d['wr'] @ F.binary_cross_entropy_with_logits(
        pooled+d['cmd'] @ p['cmd'], d['truth'], reduction='none')
    loc = -(d['we']*(logp[d['pos']]+d['entropy'])).sum()
    penalty = sum((v-int(k.endswith('gain'))).square().sum() for k, v in p.items())
    return risk, loc, risk+loc+.0001*penalty


def fit_one(kind, x, d):
    p = new_state(kind, x)
    opt = torch.optim.Adam(p.values(), lr=.03)
    curve = []
    for step in range(80):
        opt.zero_grad()
        risk, loc, loss = objective(kind, p, x, d)
        check(torch.isfinite(loss).item(), 'objective')
        loss.backward()
        check(all(torch.isfinite(v.grad).all().item() for v in p.values()), 'gradient')
        opt.step()
        curve.append([step+1, risk.item(), loc.item(), loss.item()])
        if step in (0, 19, 39, 59, 79):
            print(kind, curve[-1], flush=True)
    return {k: v.detach().numpy().copy() for k, v in p.items()}, curve


def branch(kind, p, z, bins, side, shift=0):
    """No call to, or result from, the opposite reader is needed here."""
    key = 'r' if kind == 'tied' else side
    a = z['G'] @ p[key+'G']
    r = np.zeros_like(a)
    if kind != 'geometry':
        h = z['H'] @ p[side+'H' if kind == 'independent' else 'H']
        axis, resid = split(h.reshape(-1, 15, 26, 8))
        u, v = p[key+'gain']
        a += u*axis.reshape(-1, 8)
        r = v*np.roll(resid, shift, axis=2).reshape(-1, 8)
    width = bins.sum(-1)
    mask = width > 0
    s = np.full(mask.shape, -np.inf)
    d = np.zeros_like(s)
    s[mask] = (np.einsum('ajk,jk->aj', bins, a)[mask]/width[mask]
               +np.log(width[mask]/320))
    d[mask] = np.einsum('ajk,jk->aj', bins, r)[mask]/width[mask]
    return s, d


def pool(cmd, base, delta, linear):
    keep = np.isfinite(base)
    check(keep[USE].any(1).all() and not keep[1].any(), 'valid queries')
    l = cmd.copy()
    l[1] = np.nan
    s = base[USE]
    if linear:
        norm = np.logaddexp.reduce(s, 1)
        norm = norm+(np.exp(s-norm[:, None])*delta[USE]).sum(1)
    else:
        norm = np.logaddexp.reduce(s+delta[USE], 1)
    l[USE] += norm-np.log(keep[USE].sum(1))
    check(np.isfinite(l[USE]).all(), 'risk')
    return l


def read_pair(kind, p, z, row, shift=0, linear=False):
    s, d = branch(kind, p, z, row['d'], 'r', shift)
    a, r = branch(kind, p, z, row['d'], 'e', shift)
    risk = pool(row['cmd'] @ p['cmd'], s, d, linear)
    if kind == 'shared' and not shift:
        for side, other, expected in [('r', 'e', (s, d)), ('e', 'r', (a, r))]:
            subset = {k: v for k, v in p.items() if not k.startswith(other) and k != 'cmd'}
            actual = branch(kind, subset, z, row['d'], side)
            check(all(np.array_equal(u, v) for u, v in zip(actual, expected)), 'private leak')
    return risk, a+r, s, d


def main(out, feat, geom, fit, job):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fi, gi, pi, train, dev = inputs(feat, geom, fit)
    ix = index(job, C4)
    check(set(ix['predictions']) == set(dev), 'development alignment')
    model = read(job, 'fitted.npz', ix['model'])
    rows = []
    for i in train:
        row = raw(i, feat, geom, fi, gi)
        row.update(standard(row, model))
        del row['V']
        row['y'] = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        rows.append(row)
    x = {k: torch.from_numpy(np.vstack([r[k] for r in rows])) for k in ('H', 'G')}
    check(all(v.dtype == DT for v in x.values()), 'precision')
    design_data = design(rows, [gi[i]['group'] for i in train], False)
    check(design_data['counts'] == [924, 111, 12281], 'training scope')
    del rows
    states, traces = {}, {}
    for k in FITS:
        states[k], traces[k] = fit_one(k, x, design_data)
    del x, design_data
    state_pin = save(out/'readers.npz', {k+'__'+n: v for k, p in states.items() for n, v in p.items()})
    with (out/'loss.json').open('x') as f:
        json.dump(traces, f, allow_nan=False)
    files = {}
    for i in dev:
        row = raw(i, feat, geom, fi, gi)
        z = standard(row, model)
        old = read(job, i+'.npz', ix['predictions'][i])
        c2 = read(fit, i+'.npz', pi['predictions'][i])
        record = dict(c4=old['joint'], c4_loc=old['joint_source'], cg=c2['CG_loc'],
                      cover=row['d'].sum(2))
        for m in ARMS[:-1]:
            k = m if m in FITS else 'shared'
            pred, loc, s, d = read_pair(k, states[k], z, row, 13 if m == 'shift' else 0,
                                        m in ('linear', 'no_j'))
            record[m] = pred
            record[m+'_loc'] = loc
            check(np.array_equal(np.isfinite(loc), old['mask']), 'mask')
            if m in ('shared', 'independent', 'tied'):
                record[m+'_base'], record[m+'_delta'] = s, d
        close(record['shared_loc'], record['no_j_loc'])
        check((record['shared'][USE] >= record['no_j'][USE]-1e-11).all(), 'convexity')
        files[i] = save(out/(i+'.npz'), record)
    sizes = {k: sum(v.size for v in state.values()) for k, state in states.items()}
    with (out/'index.json').open('x') as f:
        json.dump(dict(files=files, c4=C4, sizes=sizes, params=state_pin, trace=sha(out/'loss.json'),
                       seed=SEED, counts=[924, 111, 12281]), f)
    print('sealed', len(files), sizes, flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
