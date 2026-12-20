"""Paired layout bootstrap, including re-matching each draw's off-layout controls."""
from itertools import product

import numpy as np

from experiments.E4_29_increment.run import SEEDS, SIDES, check
from .metrics import EPS, TERMS

SEED = 443
DRAWS = 10000
GATES = ('R', 'H', 'J', 'K')
CROSSED = ('d', 'v', 'natural', 'roundtrip', 'current')
FACTORS = ('d0', 'd1', 'v0', 'v1', 'd', 'v', 'natural', 'interaction')
OMIT = SEEDS.index(41510) + 1
FIRST_DRAW = len(SEEDS) + 1


def group_key(row):
    return tuple(row[k] for k in ('seed', 'side', 'opposite', 'n'))


def ordered(rows, stage):
    selected = [row for row in rows if row['stage'] == stage]
    indexes = {group_key(r): r for r in selected}
    noise = (0, 1) if stage == 'model' else (None,)
    keys = list(product(SEEDS, SIDES, (0, 1), noise))
    check(len(selected) == len(indexes) and set(indexes) == set(keys), f'{stage} group census')
    return [indexes[k] for k in keys]


def weights():
    """First full sample, then 12 omissions, then unfiltered bootstrap weights."""
    n = len(SEEDS)
    rng = np.random.default_rng(SEED)
    eye = np.eye(n, dtype=int)
    draws = eye[rng.integers(n, size=(DRAWS, n))].sum(axis=1)
    return np.vstack([np.ones(n, dtype=int), 1 - eye, draws])


def rematch(a, w):
    """a[target, source, within-layout group]. Exclude every copy of the target."""
    n, m, g = a.shape
    check(n == m == w.shape[1] and (w >= 0).all()
          and np.isfinite(a).all(), 'off-layout dimensions')
    denom = w.sum(axis=1, keepdims=True) - w
    check((denom > 0).all(), 'no distinct layout')
    off = a.copy()
    idx = np.arange(n)
    off[idx, idx] = 0
    mismatch = (w @ off.transpose(1, 0, 2).reshape(n, n * g)).reshape(-1, n, g)
    return a[idx, idx][None, :, :] - mismatch / denom[:, :, None]


def attach_cross(rows, effects):
    """Rows are source-major. Re-index all projections by the *target's* mask and N."""
    layouts = len(SEEDS)
    count = len(rows) // layouts
    denom = np.array([r['N'] for r in rows]).reshape(layouts, count)
    matrices, ledger = {}, []
    for effect in effects:
        numerators = np.array([r['projection'][effect] for r in rows])
        raw = numerators.reshape(layouts, count, layouts).transpose(2, 0, 1)
        a = raw / denom[:, None, :]
        own = np.array([r['terms'][effect]['R'] for r in rows]).reshape(layouts, count)
        check(np.max(abs(own - a[np.arange(layouts), np.arange(layouts)])) <= EPS,
              'cross-layout diagonal')
        point = rematch(a, np.ones((1, layouts), dtype=int))[0]
        matrices[effect] = a
        for index, row in enumerate(rows):
            i, group = divmod(index, count)
            k = float(point[i, group])
            row['terms'][effect]['K'] = k
            row['numerator'][effect]['K'] = k * row['N']
            ledger.append(dict(target=row['seed'], side=row['side'], opposite=row['opposite'],
                               n=row['n'], effect=effect, N=row['N'], sources=list(SEEDS),
                               numerator=raw[i, :, group].tolist(), a=a[i, :, group].tolist(), K=k))
    for row in rows:
        del row['projection']
    return matrices, ledger


def ranks(x, tol):
    return np.where(abs(x) <= tol, .5, (x > 0).astype(float))


def counts(x, tol):
    return dict(n=x.size, wins=int((x > tol).sum()), losses=int((x < -tol).sum()),
                ties=int((abs(x) <= tol).sum()))


def estimates(x, w, tol):
    """x is fixed [layout, group] or rematched [sample, layout, group]."""
    values = np.stack([x.mean(axis=-1), abs(x).mean(axis=-1),
                       ranks(x, tol).mean(axis=-1)], axis=-1)
    if x.ndim == 2:
        return (w @ values) / w.sum(axis=1, keepdims=True)
    check(x.shape[:2] == w.shape, 'bootstrap dimensions')
    return np.einsum('bi,bik->bk', w, values) / w.sum(axis=1, keepdims=True)


def interval(values):
    check(np.isfinite(values).all(), 'bootstrap nonfinite')
    return [float(values[0]), *np.percentile(values[FIRST_DRAW:], [2.5, 97.5]).tolist()]


def descriptive(rows, effect, term, x, estimates_by_draw, tol):
    seed_stats = estimates(x, np.eye(len(SEEDS), dtype=int), tol)
    keys = ('mean', 'magnitude', 'rank')
    output = {k: interval(estimates_by_draw[:, j]) for j, k in enumerate(keys)}
    output.update(effect=effect, term=term, **counts(x, tol),
                  undefined_draws=DRAWS - len(estimates_by_draw) + FIRST_DRAW,
                  layouts=[dict(seed=s, **dict(zip(keys, m.tolist(), strict=True)),
                                **counts(x[i], tol)) for i, (s, m) in enumerate(zip(SEEDS, seed_stats))],
                  leave_one=[dict(omitted=s, **dict(zip(keys, m.tolist(), strict=True)))
                             for s, m in zip(SEEDS, estimates_by_draw[1:FIRST_DRAW], strict=True)],
                  without_41510=dict(zip(keys, estimates_by_draw[OMIT].tolist(), strict=True)))
    i = int(x.argmin())
    row = rows[i]
    output['worst'] = dict(key=group_key(row), value=float(x.flat[i]), p=row['p'])
    if effect == 'd':
        pos = np.array([r['terms']['d']['p'] > 0 for r in rows])
        output['given_positive_original_d'] = counts(x.ravel()[pos], tol)
    return output


def evaluate(groups, controls, accuracy):
    """Every effect keeps its original denominator. No noise duplication for controls."""
    w = weights()
    valid = (w > 0).sum(axis=1) >= 2
    check(valid[:FIRST_DRAW].all() and valid[FIRST_DRAW:].any(), 'K resamples')
    summary, series, ledger = {}, {}, []
    for stage, effects in (('model', FACTORS), ('roundtrip', ('roundtrip',)), ('current', ('current',))):
        rows = ordered(groups if stage == 'model' else controls, stage)
        cross, extra = attach_cross(rows, [k for k in effects if k in CROSSED])
        ledger.extend(extra)
        for effect in effects:
            summary[effect] = {}
            terms = (*TERMS, 'K') if effect in cross else TERMS
            for term in terms:
                tol = 0 if term == 'p' else EPS
                point = np.array([r['terms'][effect][term] for r in rows]).reshape(len(SEEDS), -1)
                if term == 'K':
                    rematched = rematch(cross[effect], w[valid])
                    check(np.max(abs(rematched[0] - point)) <= EPS, 'K point')
                    vals = estimates(rematched, w[valid], tol)
                else:
                    vals = estimates(point, w, tol)
                if effect == 'current':
                    check((abs(point) <= tol).all() and (abs(vals[:, 0]) <= tol).all(), 'static control')
                summary[effect][term] = descriptive(rows, effect, term, point, vals, tol)
                if effect in ('d', 'roundtrip') and term in GATES:
                    series[effect, term] = vals[:, 0]
    base = bool(accuracy >= .9 and summary['roundtrip']['p']['rank'][0] >= .9)
    gates = {}
    for term in GATES:
        paired = series['d', term] - .01 * series['roundtrip', term]
        delta = interval(paired)
        rank = summary['d'][term]['rank']
        control = summary['roundtrip'][term]
        calibrated = base and control['rank'][0] >= .9 and control['mean'][1] > 0
        prefixes = (all(summary[e][term]['rank'][0] > .5 for e in ('d0', 'd1'))
                    if term != 'K' else None)
        omissions = paired[1:FIRST_DRAW]
        passes = rank[0] >= .6 and rank[1] > .5 and delta[1] > 0 and omissions.min() > 0
        gates[term] = dict(calibrated=calibrated, d_rank=rank, rt_rank=control['rank'],
                           rt_mean=control['mean'], both_prefixes=prefixes, d_minus_001_rt=delta,
                           leave_one=dict(zip(SEEDS, omissions.tolist(), strict=True)),
                           without_41510=float(paired[OMIT]),
                           passed=bool(passes and prefixes is not False) if calibrated else None)
    calibrated = all(g['calibrated'] for g in gates.values())
    decision = dict(original_calibrated=base, calibrated=calibrated, gates=gates,
                    investigate=all(g['passed'] for g in gates.values()) if calibrated else None,
                    undefined_k_draws=int((~valid).sum()), draws=DRAWS, seed=SEED,
                    layouts=list(SEEDS), interval_order=['point', 'p2.5', 'p97.5'])
    stats = [item for family in summary.values() for item in family.values()]
    return decision, stats, ledger
