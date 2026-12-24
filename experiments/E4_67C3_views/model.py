"""Cross-view prediction and transfer to the frozen C2 query."""
from collections import Counter
import json

import numpy as np

from experiments.E4_67C2_local.run import check, sha, read, shift
from experiments.E4_67C3_views.pairs import GEOM, slots

FEATURES = 'c0097e3e35a17c53763c957c7792a59ba2e21620fcfbf0955018a9658c0e925e'
FIT = 'dd819604093e921e1d9bbcbf031f687a179d5e3611dcd426a9d48846009f1051'
CHANNELS = ('C', 'H', 'R', 'V')
LEARNED = ('CH', 'HH', 'wrong')
SIM = LEARNED + ('shift', 'H', 'C', 'R', 'V')
METHODS = ('rotation', 'position', 'uniform', 'CG') + SIM
CELLS = np.arange(390)
UV = np.column_stack((CELLS % 26, CELLS // 26))*32 + 15.5


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def inputs(feat, geom, fit):
    for d, pin in zip((feat, geom, fit), (FEATURES, GEOM, FIT)):
        check(sha(d/'index.json') == pin, 'C2 archive')
    fi, gi, pi = [json.loads((d/'index.json').read_bytes()) for d in (feat, geom, fit)]
    train = [k for k in gi if gi[k]['split'] == 'train']
    dev = [k for k in gi if gi[k]['split'] == 'dev']
    check(set(dev) == set(pi['predictions']) and len(train) == 28 and len(dev) == 23 and
          not {gi[i]['group'] for i in train} & {gi[i]['group'] for i in dev}
          and all(gi[i]['source'] == fi[i]['source'] for i in gi), 'isolation')
    return fi, gi, pi, train, dev


def load_x(i, feat, geom, fi, gi):
    g = read(geom, i+'.npz', gi[i]['sha'])
    check(('target' in g) == (gi[i]['split'] == 'train'), 'C2 split')
    f = read(feat, i+'.npz', fi[i]['sha'])
    x = dict(C=f['C'], H=f['H'], V=f['V'], R=g['R'])
    check(all(len(v) == len(g['poses'])*390 for v in x.values()), 'grid')
    return x, g


def links(folder, i, table):
    path = folder/(i+'.npy')
    check(sha(path) == table[i], 'pair pin')
    return np.load(path, allow_pickle=False)


def train_model(folder, feat, geom, fi, gi, train):
    pin = json.loads((folder/'index.json').read_bytes())
    check(set(train) == set(pin) and (folder/'exit').read_text().strip() == '0', 'train')
    raw, relations, model = {}, {}, {}
    for i in train:
        raw[i], g = load_x(i, feat, geom, fi, gi)
        ids = links(folder, i, pin)
        row, u = np.nonzero(ids >= 0)
        s, t = np.asarray(slots(len(g['poses'])))[row].T
        if len(row):
            relations[i] = s*390+u, t*390+ids[row, u]
    print('training', len(relations), sum(len(a) for a, b in relations.values()), flush=True)
    full, active = [Counter(gi[i]['group'] for i in keys) for keys in (train, relations)]
    check(len(active) > 1, 'no independent training')
    for k in CHANNELS:
        model[k] = sum(raw[i][k].mean(0)/full[gi[i]['group']] for i in train)/len(full)
    for k in ('C', 'H'):
        for i in train:
            raw[i][k] = unit(raw[i][k]-model[k])
    # Collapse repeated projections by source before the normal equations.
    for k in ('C', 'H'):
        cov = np.zeros((2048, 2048))
        rhs = {m: np.zeros_like(cov) for m in LEARNED if m[0] == k or (k == 'C' and m == 'wrong')}
        for i, (src, dst) in relations.items():
            weight = 1/(len(active)*active[gi[i]['group']]*len(src))
            a, inv, count = np.unique(src, return_inverse=True, return_counts=True)
            x = raw[i][k][a]
            cov += weight*(x.T @ (x*count[:, None]))
            for m in rhs:
                y = raw[i]['H']
                if m == 'wrong':
                    y = shift(y)
                sums = np.zeros_like(x)
                np.add.at(sums, inv, y[dst])
                rhs[m] += weight*(x.T @ sums)
        for m in rhs:
            model[m] = np.linalg.solve(cov+.001*np.eye(2048), rhs[m])
            check(np.isfinite(model[m]).all(), 'nonfinite mapping')
            print('fit', m, flush=True)
    return model


def vectors(x, model):
    a = {k: unit(x[k]-model[k]) for k in CHANNELS}
    for m in LEARNED:
        a[m] = unit(a['H' if m == 'HH' else 'C'] @ model[m])
    a['roll'] = shift(a['H'])
    return {k: v.reshape(-1, 390, v.shape[-1]) for k, v in a.items()}


def project(k, rel):
    ray = np.column_stack(((UV-k[:2, 2])/k.diagonal()[:2], np.ones(390)))
    vec = ray @ rel[:3, :3].T
    def coords(x):
        return x[..., :2]/x[..., 2:] * k.diagonal()[:2] + k[:2, 2]
    pts = vec[:, None]*((np.arange(80)+.5)*.05)[:, None] + rel[:3, 3]
    good = pts[:, :, 2] > 1e-7
    pix = np.full((390, 80, 2), -1.)
    pix[good] = coords(pts[good])+.5
    good &= ((pix >= 0) & (pix < (832, 480))).all(2)
    cell = np.full((390, 80), -1, dtype=int)
    loc = (pix[good]//32).astype(int)
    cell[good] = loc[:, 1]*26+loc[:, 0]
    rotation = np.zeros_like(UV)
    valid = vec[:, 2] > 1e-7
    rotation[valid] = coords(vec[valid])
    return cell, rotation, valid


def adjust(prob, update):
    p = prob[:, :80]
    changed = p*np.exp(update)
    total = changed.sum(1, keepdims=True)
    out = prob.copy()
    out[:, :80] = changed*np.divide(p.sum(1, keepdims=True), total,
                                    out=np.zeros_like(total), where=total > 0)
    out[(update == 0).all(1)] = prob[(update == 0).all(1)]
    check(np.allclose(out.sum(1), 1, atol=1e-12, rtol=0) and
          np.all(out[prob == 0] == 0), 'mass')
    return out


def route(cell, rotation, valid, prob):
    row, depth = np.nonzero(cell >= 0)
    idx = cell[row, depth]
    address = row*390+idx
    def bins(vals):
        return np.bincount(address, weights=vals, minlength=390*390).reshape(390, 390)
    mass = bins(prob[row, depth])
    count = bins(None)
    cand = count > 0
    size = cand.sum(1)
    def choose(v):
        return np.where(size > 0, np.where(cand, v, -np.inf).argmax(1), -1)
    dist = lambda uv: -((uv[:, None]-UV)**2).sum(2)
    ranks = dict(rotation=np.where(valid, choose(dist(rotation)), -1),
                 position=choose(dist(UV)), uniform=choose(count),
                 CG=np.where(mass.max(1) > 0, choose(mass), -1))
    return cand, size, ranks, choose


def transport(i, j, v, cell, cand, size, ranks, choose, target=None):
    row, depth = np.nonzero(cell >= 0)
    updates, alignment = {}, {}
    for m in SIM:
        a = v['CH' if m == 'shift' else m][i]
        b = v['roll' if m == 'shift' else ('H' if m in LEARNED else m)][j]
        sim = a @ b.T
        ranks[m] = choose(sim)
        avg = (sim*cand).sum(1)/np.maximum(size, 1)
        z = np.zeros(cell.shape, float)
        z[row, depth] = sim[row, cell[row, depth]]-avg[row]
        updates[m] = z
        if target is not None:
            ok = target >= 0
            r = CELLS[ok]
            y = target[ok]
            actual = sim[r, y].copy()
            sim[~cand] = -np.inf
            sim[r, y] = -np.inf
            wrong = sim[r].max(1)
            alignment[m] = (actual, actual-wrong)
    return updates, alignment
