"""Predict physical support and no-witness risk from frozen history at action addresses."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C7B_residual.predict import (
    C4, USE, check, index, inputs, raw, read, sha, standard, close, save)
from experiments.E4_67C4A_audit.run import MIRRORS
from experiments.E4_67C4_safety.head import design, norm_pools, SEED
from experiments.E4_67C2_local.geometry import addresses
from experiments.E4_67C2_local.run import shift

C7C = 'c117783afcbe7a01a172ba56d6d7721e134ae8204d0f5b0dae9fd2e7003aae8c'
FITS = ('relation', 'unpaired', 'geometry')
ARMS = FITS+('shift', 'slot')
RISK = ARMS+('c4', 'independent')
DIRECTION = ARMS+('c4', 'cover', 'cg')
READERS = RISK+('cover', 'cg')


def differences(bins, a, b):
    u, v = bins[[a, b]].astype(np.int64)
    x, y = u.sum(1), v.sum(1)
    common = (x > 0) & (y > 0)
    cross = u*y[:, None]-v*x[:, None]
    delta = np.zeros_like(u, dtype=float)
    delta[common] = cross[common]/(x[common]*y[common])[:, None]
    return common, delta, (cross != 0).any(1)


def contrasts(bins, support):
    for a, b in MIRRORS:
        mask, delta, different = differences(bins, a, b)
        x = mask & support[a] & ~support[b]
        y = mask & support[b] & ~support[a]
        if x.any() or y.any():
            yield a, b, x, y, delta, different


def training_pairs(rows, groups):
    units, hist, parts = [], [], []
    start = 0
    for h, (row, g) in enumerate(zip(rows, groups, strict=True)):
        pairs = list(contrasts(row['d'], row['y']['count'] > 0))
        if pairs:
            hist.append(g)
        for a, b, x, y, dq, varying in pairs:
            n = int(x.any())+int(y.any())
            units.append(dict(history=h, group=g, a=a, b=b, nx=int(x.sum()), ny=int(y.sum()),
                              varying=int((varying & (x | y)).sum())))
            for mask, sign in ((x, 1), (y, -1)):
                if mask.any():
                    parts.append((g, start+np.flatnonzero(mask), sign*dq[mask], len(pairs)*n))
        start += len(row['G'])
    counts = Counter(hist)
    check(parts and sum(u['varying'] for u in units) > 0, 'no trainable contrasts')
    cell = np.concatenate([k for g, k, d, n in parts])
    delta = np.vstack([d for g, k, d, n in parts])
    w = np.concatenate([np.full(len(k), 1/(len(counts)*counts[g]*n*len(k)))
                        for g, k, d, n in parts])
    close(w.sum(), 1.)
    close(delta.sum(1), 0.)
    return tuple(torch.from_numpy(v) for v in (cell, delta, w)), units


def target(d):
    support = torch.bincount(d['a'][d['pos']], minlength=len(d['truth'])) > 0
    block = d['truth'].bool()
    check(not torch.any(support & ~block), 'non-block positive')
    return block.long()+(block & ~support).long()


def objective(x, d, y, pairs, p, paired):
    z = x['G'] @ p['G']
    if 'H' in p:
        z = z+x['H'] @ p['H']
    z = z.reshape(-1, 2, 8)
    logit = []
    for head in range(2):
        s = (z[d['cell'], head]*d['q']).sum(1)+d['offset']
        pooled, logp = norm_pools(s, d['a'], d['width'])
        logit.append(pooled+d['cmd'] @ p['cmd'][:, head])
        if head == 0:
            loc = -(d['we']*(logp[d['pos']]+d['entropy'])).sum()
    raw_logits = torch.stack([torch.zeros_like(logit[0]), *logit], 1)
    outcome = d['wr'] @ F.cross_entropy(raw_logits, y, reduction='none')
    k, delta, weights = pairs
    relation = weights @ F.softplus(-(z[k, 0]*delta).sum(1))
    loss = outcome+loc+(relation if paired else 0.)+.0001*sum(v.square().sum() for v in p.values())
    return outcome, loc, relation, loss


def fit_one(name, x, d, y, pairs):
    dims = dict(G=(x['G'].shape[1], 16), cmd=(4, 2))
    if name != 'geometry':
        dims['H'] = (x['H'].shape[1], 16)
    p = {k: torch.zeros(shape, dtype=torch.float64, requires_grad=True) for k, shape in dims.items()}
    opt = torch.optim.Adam(p.values(), lr=.03)
    trace = []
    for step in range(80):
        opt.zero_grad()
        values = objective(x, d, y, pairs, p, name != 'unpaired')
        check(bool(torch.isfinite(torch.stack(values)).all()), 'nonfinite objective')
        values[-1].backward()
        check(all(torch.isfinite(v.grad).all().item() for v in p.values()), 'gradient')
        opt.step()
        trace.append([step+1, *[v.item() for v in values]])
        if step in (0, 19, 39, 59, 79):
            print(name, trace[-1], flush=True)
    return {k: v.detach().numpy().copy() for k, v in p.items()}, trace


def scores(bins, local):
    width = bins.sum(-1)
    mask = width > 0
    s = np.full(width.shape, -np.inf)
    s[mask] = (np.einsum('ajk,jk->aj', bins, local)[mask]/width[mask]
               +np.log(width[mask]/320))
    return s


def evaluate(x, row, p, method):
    z = x['G'] @ p['G']
    if 'H' in p:
        hidden = x['H'] @ p['H']
        if method == 'shift':
            hidden = shift(hidden)
        if method == 'slot':
            hidden = np.repeat(hidden.reshape(-1, 390, 16).mean(1), 390, axis=0)
        z = z+hidden
    source, blind = np.split(z, 2, axis=1)
    logits = row['cmd'] @ p['cmd']
    for j, field in enumerate((source, blind)):
        s = scores(row['d'], field)[USE]
        logits[USE, j] += np.logaddexp.reduce(s, 1)-np.log(np.isfinite(s).sum(1))
    logits[1] = np.nan
    check(np.isfinite(logits[USE]).all(), 'two outcomes')
    return logits, source


def baseline(i, feat, geom, fit, fi, gi, pi, job, c4, pc, c7c, norm):
    row = raw(i, feat, geom, fi, gi)
    x = standard(row, norm)
    p = read(job, i+'.npz', c4['predictions'][i])
    old = read(pc, i+'.npz', c7c['files'][i])
    m = read(fit, i+'.npz', pi['predictions'][i])
    obs = read(geom, i+'.npz', gi[i]['sha'])
    check(set(obs) == {'K', 'poses', 'moves', 'R'}, 'input boundary')
    dense, _ = addresses(obs['K'], obs['poses'], obs['moves'])
    cg = np.einsum('atb,tb->at', dense, m['CG'][:, :80])/4
    close(cg.max(1), m['CG_score'])
    check(np.array_equal(np.where(cg.max(1) > 0, cg.argmax(1), -1), m['CG_loc']), 'CG')
    source = x['H'] @ norm['joint__H']+x['G'] @ norm['joint__G']
    close(scores(row['d'], source), p['joint_source'])
    close(old['c4'], p['joint'])
    check(np.array_equal(row['d'].sum(2), old['cover']), 'addresses')
    return row, x, dict(bins=row['d'], cg=cg, c4_z=source, c4=p['joint'],
                        independent=old['independent'],
                        independent_top=old['independent_loc'].argmax(1))


def main(out, feat, geom, fit, job, pc):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fi, gi, pi, train, dev = inputs(feat, geom, fit)
    c4, c7c = index(job, C4), index(pc, C7C)
    norm = read(job, 'fitted.npz', c4['model'])
    rows = []
    for i in train:
        row = raw(i, feat, geom, fi, gi)
        row.update(standard(row, norm))
        del row['V']
        row['y'] = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        rows.append(row)
    x = {k: torch.from_numpy(np.vstack([r[k] for r in rows])) for k in ('H', 'G')}
    check(all(v.dtype == torch.float64 for v in x.values()), 'double precision')
    groups = [gi[i]['group'] for i in train]
    d = design(rows, groups, False)
    y = target(d)
    pairs, units = training_pairs(rows, groups)
    nclass = torch.bincount(y).tolist()
    counts = dict(classes=nclass, support_before=sum(int((r['y']['count'][USE] > 0).any(1).sum())
                                                  for r in rows), units=len(units), cells=len(pairs[0]),
                  varying=sum(u['varying'] for u in units), groups=len({u['group'] for u in units}),
                  histories=len({u['history'] for u in units}),
                  both=sum(int(u['nx'] > 0 and u['ny'] > 0) for u in units))
    check(d['counts'] == [924, 111, 12281] and nclass == [761, 111, 52]
          and counts['support_before'] == 111, 'train counts')
    print('training', counts, flush=True)
    prior = (d['wr'][y == 1].sum()/d['wr'][y > 0].sum()).item()
    with (out/'pairs.json').open('x') as f:
        json.dump(units, f)
    del rows
    models, traces = {}, {}
    for name in FITS:
        models[name], traces[name] = fit_one(name, x, d, y, pairs)
    del x, d, pairs
    state = save(out/'models.npz', {m+'__'+k: v for m, p in models.items() for k, v in p.items()})
    with (out/'loss.json').open('x') as f:
        json.dump(traces, f, allow_nan=False)
    files = {}
    for i in dev:
        row, x, record = baseline(i, feat, geom, fit, fi, gi, pi, job, c4, pc, c7c, norm)
        for name in ARMS:
            p = models[name if name in FITS else 'relation']
            record[name], record[name+'_z'] = evaluate(x, row, p, name)
        files[i] = save(out/(i+'.npz'), record)
        print('sealed', len(files), flush=True)
    with (out/'index.json').open('x') as f:
        json.dump(dict(files=files, seed=SEED, counts=counts, group_prior=prior, c4=C4, c7c=C7C,
                       models=state, trace=sha(out/'loss.json'), pairs=sha(out/'pairs.json')), f)
    print('sealed panel', len(files), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
