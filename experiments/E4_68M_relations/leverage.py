"""M29a. OUT MODEL FIT DENSITY. No outcomes. Frozen point edits only."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import pipeline as pl, fullsensor_score as fs
from .curve_fit import pinned

ARMS = pl.ARMS
SEEDS = pl.ch.SEEDS
K = 4
OWNER = '21a66224681def5910f9a2bfe0397d7feb46261805984b81d244a0d58f57aec2'


def load(out, folder, expected):
    check(pinned(out, folder) == expected, 'parent hash')
    info = json.loads((folder/'done.json').read_bytes())
    check(digest(folder/'cases.npz') == info['files']['cases.npz'], 'parent cases')
    return np.load(folder/'cases.npz', allow_pickle=False)


def best(prior, w, b, limit):
    """Return an exact optimum for the shared deletion set. Preserve all other sites."""
    n = prior.shape[1]
    check(prior.shape == (3, n) and n and np.isfinite(prior).all()
          and ((0 <= prior) & (prior <= 1)).all() and (w >= 0).all(), 'monotone response')
    # A useful deletion precedes the first surviving item in at least one
    # seed order. Restrict to the union of the first k sites per seed.
    order = np.argsort(-prior, axis=1, kind='stable')[:, :limit+1]
    size = min(limit, n)
    pool = np.unique(order[:, :size])
    selections = np.asarray(list(itertools.combinations(pool, size)), dtype=int)
    peaks = np.take_along_axis(prior, order, axis=1)
    dropped = (order[None, :, :, None] == selections[:, None, None, :]).any(-1)
    remainder = np.where(dropped, 0., peaks).max(-1)
    means = expit(remainder.astype(float)*w+b).mean(-1)
    i = means.argmin()
    return means[i], selections[i]


def replay(z, model, density, meta, arm):
    ids = model['ids']
    fixed = z['fixed_prob'][ids]
    face = z[arm+'__hit'][ids].any(-1)
    hit = z[arm+'_6801_hit'][ids].copy()
    check(all(np.array_equal(hit, z[f'{arm}_{seed}_hit'][ids])
              for seed in SEEDS[1:]), 'seed correspondence')
    rows = model[arm+'_rows'][:, :3].astype(int)
    key = np.searchsorted(ids, rows[:, 0]), rows[:, 1], rows[:, 2]
    keep = model[arm+'_support']
    check(hit[key].all() and np.isin(keep, [0, 1]).all(), 'source mask')
    hit[key] = keep.astype(bool)
    raw = np.stack([z[f'source_{s}'][ids] for s in SEEDS], 1)
    law = np.array([pl.ch.sh.read_law(density, meta, f'{arm}_{s}', z['fold'])
                    for s in SEEDS])
    w, b = law.transpose(1, 2, 0)[:, ids]
    check(np.isfinite(raw).all() and np.isfinite(law).all()
          and (w >= 0).all() and 0 <= fixed.min() <= fixed.max() <= 1, 'score range')
    peak = np.stack([(hit*raw[:, j, None]).max(-1) for j in range(3)], -1)
    def combine(x):
        return fixed+(1.-fixed)*x
    base = combine(expit(peak.astype(float)*w[:, None]+b[:, None]).mean(-1))
    alarm = (base >= .5) | face
    err = float(np.abs(model[arm+'_risk']-base).max())
    check(err < 1.e-6 and np.array_equal(alarm, model[arm]), 'unperturbed replay '+arm)
    cnt = hit.sum(-1)
    highest = np.where(cnt > 0, combine(expit(w+b).mean(-1)[:, None]), base)
    lowest = combine(expit(b).mean(-1)[:, None])
    chosen = np.full((*cnt.shape, K), -1, np.int32)
    one = chosen[..., 0].copy()
    floor = np.broadcast_to(base[..., None], chosen.shape).copy()
    top = chosen.copy()
    for i, a in zip(*np.nonzero(cnt), strict=True):
        loc = np.flatnonzero(hit[i, a])
        scores = raw[i][:, loc]
        rank = np.argsort(-scores.mean(0), kind='stable')[:K]
        top[i, a, :len(rank)] = loc[rank]
        for budget in (1, K):
            value, remove = best(scores, w[i], b[i], budget)
            floor[i, a, budget-1] = fixed[i, a]+(1.-fixed[i, a])*value
            if budget == 1:
                one[i, a] = loc[remove[0]]
            if budget == K:
                chosen[i, a, :len(remove)] = loc[remove]
    lo1, lo4 = floor[..., 0], floor[..., -1]
    for x, y in zip((lowest, lo4, lo1, base), (lo4, lo1, base, highest), strict=True):
        check((x <= y+1.e-12).all(), 'ordered bounds')
    for score in (lowest, lo1, lo4, highest):
        changed = ~face & (score != base)
        check((np.abs(score[changed]-.5) > 1.e-6).all(), 'edit too close to rounding')
    return dict(one=one, base=base, face=face, fixed=fixed, count=cnt, selected=chosen,
                rank=top, lo1=lo1, lo4=lo4, loall=lowest, hi=highest), err


def main(out, model, fit, density):
    check(pinned(out, density) == pl.ch.tr.PINS['density'], 'calibration')
    meta = json.loads((density/'done.json').read_bytes())
    errors = {}
    with load(out, model, fs.PINS['model']) as old, load(out, fit, fs.PINS['fit']) as z:
        records = dict(ids=old['ids'])
        for arm in ARMS:
            fields, errors[arm] = replay(z, old, density, meta, arm)
            records.update({arm+'_'+k: v for k, v in fields.items()})
    files = {'cases.npz': pl.ch.tr.signature_targets.save(out, 'cases.npz', **records)}
    seal(out, files=files, script=digest(Path(__file__)), errors=errors,
         model=fs.PINS['model'], fit=fs.PINS['fit'], density=pl.ch.tr.PINS['density'],
         scope='Sensitivity only. No physical return implies a source weight of zero or one.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
