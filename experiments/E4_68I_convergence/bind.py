"""I2. Frozen centre-motion attribution on F3 training histories.

A source is a projected centre ray and a candidate half-second. The frozen G4
residual is shared across sources. Neither term identifies a physical object.
No fitting, policy decisions, supplemental depth requests or execution.
"""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as r
from experiments.E4_68F_relations.score import comparisons
from experiments.E4_68G_relations.feedback import digest, seal
from experiments.E4_68G_relations.posterior import private_csv, outcomes
from experiments.E4_68H_relations.interval import _half_distances
from experiments.E4_68H5_update.motion import sigmoid

UPDATE = '409cebe0286a232b88755d2d80cec0dc3b6cf8b2d10e58fbb6a47fea67f544a0'
JUDGE = '86998a020e3d0dd3f6f6169a30c1e69c1c31fc798e9dcef689c75348ab02bcb6'
AXES = (-2, -1)


def close(actual, expected, name):
    r.check(np.allclose(actual, expected, rtol=0., atol=1.e-11), name)


def allocate(votes, beta):
    """Distribute each H5 peak equally over tied winners and each mean over all rays."""
    r.check(votes.ndim == 4 and votes.shape[1:3] == (2, 2) and votes.shape[-1] > 0
            and np.isfinite(votes).all() and (votes >= 0).all()
            and beta.shape == (8,) and np.isfinite(beta).all(), 'H5 contribution shapes')
    peak = votes.max(-1, keepdims=True)
    winners = votes == peak
    parts = winners * peak / winners.sum(-1, keepdims=True)
    weights = beta.reshape(2, 2, 2)
    change = (parts * weights[None, :, :, 0, None]
              + votes / votes.shape[-1] * weights[None, :, :, 1, None]).sum(2)
    features = np.stack([peak[..., 0], votes.mean(-1)], -1).reshape(len(votes), 8)
    close(change.sum(AXES), features @ beta, 'H5 attribution conservation')
    return features, change


def sources(z, rays, actions, beta):
    """Same geometry and two-window agreement as H5 describe, before pooling."""
    z = z.astype(float)
    r.check(z.shape == (3, len(rays)) and (z >= 0.).all() and np.isfinite(z).all()
            and (z[-1] > 0).any(), 'centre depths')
    points = z[-1, :, None] * rays
    path = actions[:, None, :]
    static = _half_distances(points, path)
    moving = [_half_distances(points, path - 4.*dz[:, None]*rays)
              for dz in np.diff(z, axis=0)]
    base = np.exp(-.5 * (static/r.RADIUS)**2)
    u, v = [np.exp(-.5 * (d/r.RADIUS)**2) - base for d in moving]
    votes = np.stack([np.maximum(0., np.minimum(s*u, s*v)) for s in (1., -1.)], axis=2)
    valid = (z > 0.).all(0)
    votes[..., ~valid] = 0.
    features, change = allocate(votes, beta)
    # Controls for the learned coefficients. Disagreement retains the static distance.
    median = np.median([static, *moving], axis=0)
    median[..., ~valid] = static[..., ~valid]
    b = np.where(z[-1] > 0., (.199-static)/r.RADIUS, -np.inf)
    return b, change, features, (static-median)/r.RADIUS


def interventions(b, c):
    """Hold every competing score fixed during a single-source intervention."""
    r.check(b.shape == c.shape and b.ndim == 3 and b.shape[1] == 2
            and np.isfinite(c).all() and np.isfinite(b.max(AXES)).all()
            and not (c[~np.isfinite(b)] != 0.).any(), 'source coverage')
    g = b.max(AXES)
    bound = (b+c).max(AXES) - g
    # Only limit a global decrease. Never allow the negative component alone to
    # suppress an independent, unchanged rival, even when the top ray recedes.
    floor = (b+np.minimum(c, 0.)).max(AXES) - g
    total = c.sum(AXES)
    guard = np.maximum(total, floor)
    r.check((floor <= 0.).all() and (floor <= bound).all(), 'rival floor')
    return bound, guard


def shifted(change, valid):
    """Rotate over eligible ray addresses. Preserve the exact offset multiset per half."""
    transformed = change.copy()
    transformed[..., valid] = np.roll(change[..., valid], int(valid.sum())//2, axis=-1)
    close(transformed.sum(-1), change.sum(-1), 'shifted mass')
    return transformed


def transfer(prior, delta):
    r.check(((prior > 0.) & (prior < 1.)).all(), 'finite logits')
    return np.where(delta == 0., prior, sigmoid(np.log(prior)-np.log1p(-prior)+delta))


def coefficients(fits):
    result = {}
    for row in fits:
        if row['name'] == 'free':
            fold = row['fold']
            r.check(fold in range(4) and fold not in result
                    and row['train'] == [g for g in range(13) if g % 4 != fold]
                    and row['test'] == [g for g in range(13) if g % 4 == fold], 'OOF fold')
            result[fold] = np.asarray(row['coefficients'], float)
    r.check(len(fits) == 16 and len(result) == 4, 'fold coverage')
    return result


def predict(public, update, mapped):
    """No scoring target, label-derived subset or response table enters this stage."""
    with np.load(public) as data, np.load(update/'features.npz') as features:
        z = data['z'][:, r.FRAMES].reshape(39, 3, -1)
        action, k = data['action'], data['k']
        offset, center = features['offset'], features['center']
        r.check(np.array_equal(z[:, -1] > 0, data['valid'][:, -1].reshape(39, -1)),
                'validity')
    with np.load(mapped/'learned.npz') as frozen:
        prior, without = (frozen[key].astype(float) for key in ('risk', 'without'))
    beta = coefficients(json.loads((update/'fits.json').read_bytes()))
    y, x = np.divmod(np.arange(r.PATCHES), 52)
    records, changes, statics = [], [], []
    for h, a in enumerate(action):
        plane = r.motion_basis(a)
        ray = r.rays(12*x+6, 12*y+6, k[h], plane)
        b, c, features, med = sources(z[h], ray, a @ plane, beta[h//3 % 4])
        close(features, center[h], 'frozen features')
        close(b.max(AXES), offset[h], 'static prior')
        delta, guard = interventions(b, c)
        wrong, wrong_guard = interventions(b, shifted(c, (z[h] > 0.).all(0)))
        swapped, time_guard = interventions(b, c[:, ::-1])
        records.append(dict(bound=delta, guard=guard, shift=wrong, shift_guard=wrong_guard,
                            swap=swapped, swap_guard=time_guard, median=interventions(b, med)[0],
                            total=c.sum(AXES)))
        changes.append(c)
        statics.append(b)
    b, c = np.stack(statics), np.stack(changes)
    deltas = {key: np.stack([row[key] for row in records]) for key in records[0]}
    pred = {key: transfer(prior, value) for key, value in deltas.items() if key != 'total'}
    # Both cyclic sibling permutations are offline controls only.
    for n in (1, 2):
        donor = np.roll(np.arange(39).reshape(13, 3), n, axis=1).ravel()
        r.check(np.array_equal(b, b[donor]), 'different static supports')
        delta, guard = np.stack([interventions(v, u) for v, u in zip(b, c[donor], strict=True)], 1)
        pred[f'wrong{n}'] = transfer(prior, delta)
        pred[f'wrong{n}_guard'] = transfer(prior, guard)
    with np.load(update/'pred.npz') as original:
        for key in ('g4', 'free', 'static_free', 'static'):
            pred[key] = original[key]
    r.check(np.array_equal(prior, pred['g4']), 'G4 mismatch')
    close(transfer(prior, deltas['total']), pred['free'], 'H5 probability')
    close(sigmoid(offset+deltas['total']), pred['static_free'], 'H5 geometry')
    close(sigmoid(offset), pred['static'], 'geometry')
    pred['without'] = without
    for key in ('bound', 'guard', 'median'):
        pred['static_'+key] = sigmoid(offset+deltas[key])
        pred['without_'+key] = transfer(without, deltas[key])
    pred['without_free'] = transfer(without, deltas['total'])
    r.check(all(p.shape == (39, 34) and np.isfinite(p).all() and (p >= 0.).all()
                and (p <= 1.).all() for p in pred.values()), 'forecast coverage')
    return pred, action, b, c


def score(pred, action, target, judge, out):
    with np.load(target) as t:
        y, contact = t['y'], t['contact']
    with (judge/'actions.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    r.check([(int(row['h']), int(row['a'])) for row in rows] == list(np.ndindex(39, 34)),
            'judge roster')

    def read(key):
        return np.array([float(row[key]) for row in rows]).reshape(y.shape)

    r.check(all(np.array_equal(arr, read(key)) for key, arr in
                [('y', y), ('contact', contact), ('free', pred['free']), ('g4', pred['g4']),
                 ('static_free', pred['static_free'])]), 'judge disagreement')
    triple = y.reshape(13, 3, 34)
    varying = np.repeat(triple.any(1) & ~triple.all(1), 3, 0)
    g, u, s = (pred[k] >= .5 for k in ('g4', 'free', 'static_free'))
    gap = (read('center') == 0) & (read('hit') == 0)
    cohorts = dict(retain_varying=varying & y & ~g & u,
                   restore_stable=~varying & y & g & ~u,
                   shared_misses=~varying & y & gap & ~u & ~g & (read('measured') < .5),
                   free_only=y & u & ~s, static_free_only=y & ~u & s,
                   restored_free_errors=~y & ~contact & g & ~u)
    sizes = {k: int(v.sum()) for k, v in cohorts.items()}
    r.check(list(sizes.values()) == [15, 7, 143, 12, 12, 16]
            and (int(y.sum()), int(contact.sum()), int(varying.sum())) == (345, 4, 135),
            'reference cohorts')
    result = {}
    for name, p in pred.items():
        def report(mask):
            return outcomes(p[mask], pred['g4'][mask], y[mask], contact[mask])

        rank = comparisons(action, y, contact, p)
        result[name] = dict(total=outcomes(p, pred['g4'], y, contact),
                            versus_free=outcomes(p, pred['free'], y, contact),
                            stable=report(~varying), varying=report(varying),
                            parents=[report(slice(i, i+3)) for i in range(0, 39, 3)],
                            cohort_alerts={k: int((p[mask] >= .5).sum())
                                           for k, mask in cohorts.items()},
                            rank={k: rank[k] for k in ('swap', 'alt', 'did')})
    private_csv(out/'actions.csv', [
        dict(h=h, a=a, y=int(y[h, a]), contact=int(contact[h, a]), varying=int(varying[h, a]),
             gap=int(gap[h, a]), kind=int(rows[h*34+a]['kind']),
             **{key: float(p[h, a]) for key, p in pred.items()})
        for h, a in np.ndindex(y.shape)])
    return sizes, result


def save(out, name, **arrays):
    path = out/name
    with open(path, 'xb', opener=lambda p, mode: os.open(p, mode, 0o600)) as fp:
        np.savez_compressed(fp, **arrays)
    return digest(path)


def main(out, public, target, update, mapped, judge):
    r.check(digest(update/'done.json') == UPDATE and digest(judge/'done.json') == JUDGE,
            'H5 receipt')
    meta = json.loads((update/'done.json').read_bytes())
    audit = json.loads((judge/'done.json').read_bytes())
    r.check(meta['pin'] == audit['pin'] == r.PIN and meta['order'] == audit['order'] == r.ORDER
            and audit['trained'] == UPDATE and digest(public) == meta['public']
            and digest(mapped/'learned.npz') == meta['g4']
            and digest(update/'features.npz') == meta['features']
            and digest(update/'pred.npz') == meta['predictions']
            and digest(update/'fits.json') == meta['fits'], 'frozen inputs')
    pred, action, b, c = predict(public, update, mapped)
    predictions = save(out, 'pred.npz', **pred)
    sources_pin = save(out, 'sources.npz', static=b, change=c)
    r.check(digest(target) == meta['target'] and digest(judge/'actions.csv') == audit['actions'],
            'scoring targets')
    sizes, metrics = score(pred, action, target, judge, out)
    seal(out, update=UPDATE, judge=JUDGE, public=meta['public'], target=meta['target'],
         g4=meta['g4'], fits=meta['fits'], predictions=predictions, sources=sources_pin,
         actions=digest(out/'actions.csv'), metrics=metrics, cohorts=sizes,
         scope='F3 train only, frozen centre warning replay. Wrong histories offline only.',
         reference='g4', primary='bound', additional_depth=0, threshold=.5, execution=None)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
