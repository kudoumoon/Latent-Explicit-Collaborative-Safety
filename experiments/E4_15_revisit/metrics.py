"""Paired first-step directions. The score has no access to scene geometry."""
from itertools import product

import numpy as np

from experiments.E4_02_history.analyze import check
from .scene import SEEDS, SIDES


def contrast(pred, target, seed, side, other, n):
    opposite = 'right' if side == 'left' else 'left'
    without = opposite[0].upper() if other else 'O'
    with_wall = 'B' if other else side[0].upper()
    t = target[seed, side, 1].astype(float)-target[seed, side, 0]
    norm2 = float((t*t).sum())
    check(np.isfinite(t).all() and norm2 > 0, 'reference contrast')

    def direction(action):
        # Negative dt in the native Euler sampler. Same noise in both worlds.
        d = pred[seed, without, action, n].astype(float)-pred[seed, with_wall, action, n]
        check(d.shape == t.shape and np.isfinite(d).all(), 'prediction contrast')
        return (d*t).sum((0, 2, 3))

    a, b = direction(side), direction(opposite)
    return dict(seed=seed, side=side, other=other, n=n, reference_sq=norm2,
                match=float(a.sum()/norm2), away=float(b.sum()/norm2),
                interaction=float((a-b).sum()/norm2), dot=float((a-b).sum()),
                match_dots=a.tolist(), away_dots=b.tolist(),
                contributions=((a-b)/norm2).tolist())


def aggregate(rows):
    ids = {(r['seed'], r['side'], r['other'], r['n']) for r in rows}
    check(len(ids) == len(rows) and ids == set(product(SEEDS, SIDES, (0, 1), (0, 1))), 'panel keys')
    for r in rows:
        a, b = np.asarray(r['match_dots']), np.asarray(r['away_dots'])
        check(a.shape == b.shape == (4,) and r['reference_sq'] > 0, 'projection')
        check(float(a.sum()/r['reference_sq']) == r['match']
              and float(b.sum()/r['reference_sq']) == r['away']
              and float((a-b).sum()/r['reference_sq']) == r['interaction']
              and float((a-b).sum()) == r['dot']
              and ((a-b)/r['reference_sq']).tolist() == r['contributions'], 'projection values')
    def group(items):
        means = {k: float(np.mean([r[k] for r in items])) for k in ('match', 'away', 'interaction', 'dot')}
        return dict(n=len(items), **means, match_positive=sum(r['match'] > 0 for r in items),
                    positive=sum(r['interaction'] > 0 for r in items),
                    contributions=np.mean([r['contributions'] for r in items], axis=0).tolist())
    def split(k, values):
        return {str(v): group([r for r in rows if r[k] == v]) for v in values}
    total = group(rows)
    layouts, sides, noises = split('seed', SEEDS), split('side', SIDES), split('n', (0, 1))
    delta = np.array([v['interaction'] for v in layouts.values()])
    draws = np.random.default_rng(415).integers(len(delta), size=(10000, len(delta)))
    ci = np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist()
    passed = ci[0] > 0 and total['match'] > 0 and all(
        r['interaction'] > 0 for r in (*sides.values(), *noises.values()))
    return dict(total=total, layouts=layouts, by_side=sides, by_noise=noises,
                by_other=split('other', (0, 1)), ci95=ci, layout_positive=int((delta > 0).sum()),
                passed=passed)
