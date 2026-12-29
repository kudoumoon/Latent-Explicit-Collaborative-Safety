"""C9 evaluator side only. Score blind single-history predictions in raw action order.

Rates average rectangles within each history pair, pairs within a parent,
parents within a scene, and finally scenes. An unscored rectangle cannot win.
The six assignments permute whole predicted histories against fixed truths.
Anonymous indices are zero-based in input order. Pair codes 0/1/2 denote
arms 01/02/12. No identifiers, labels or scores return to a model worker.
"""
from itertools import permutations

import numpy as np


TOL = 1e-9
PAIRS = np.array([(0, 1), (0, 2), (1, 2)])
PERM = np.array(list(permutations(range(3))))
ANGLE = np.array([0, 0] + [-45, -30, -20, -10, 0, 10, 20, 30, 45]*3
                 + [-45, -30, -20, -10, 10])
# A0 is straight full length; stop (raw 1) never participates in a rectangle.
LENGTH = np.array([4, 0] + [1]*9 + [2]*9 + [3]*9 + [4]*5)


def _rectangles(labels, gate):
    """Orient a so it is blocked in arm i and free in j. Count reversals once."""
    y = np.where(gate, labels, -1)
    left, right = (y[:, col] for col in PAIRS.T)
    flip = ((left == 1) & (right == 0)) | ((left == 0) & (right == 1))
    same = (LENGTH[:, None] == LENGTH) & (LENGTH > 0)
    g, p, a, b = np.nonzero(flip[..., None] & same & (np.arange(34) >= 2)
                            & (np.arange(34)[:, None] != np.arange(34)))
    swap = (left[g, p, a] == 0).astype(int)
    i, j = PAIRS[p, swap], PAIRS[p, 1-swap]
    stable = (y[g, i, b] == 0) & (y[g, j, b] == 0)
    reverse = (y[g, i, b] == 0) & (y[g, j, b] == 1) & (a < b)
    both_free = (y[g, i, 0] == 0) & (y[g, j, 0] == 0)
    for name, mask, opposite in (
        ('main', stable & (a != 0), False),
        ('a0', stable & (a == 0), False),
        ('reverse', reverse & (a != 0), True),
        ('reverse_a0_free', reverse & (a != 0) & both_free, True),
        ('reverse_mirror', reverse & (a != 0) & (ANGLE[a] == -ANGLE[b]), True),
        ('a0_reverse', reverse & (a == 0), True),
    ):
        yield name, tuple(k[mask] for k in (g, p, i, j, a, b)), opposite


def _scores(s, rect, opposite, margin):
    g, _, i, j, a, b = rect
    # Shape [6, rectangles]. Permutation zero is the unmodified assignment.
    ai, aj = s[g, PERM[:, i], a], s[g, PERM[:, j], a]
    bi, bj = s[g, PERM[:, i], b], s[g, PERM[:, j], b]
    da, db = ai-aj, bi-bj
    complete = np.isfinite(da) & np.isfinite(db)
    if opposite:
        gap = np.minimum.reduce([da, -db, ai-bi, bj-aj])
    else:
        gap = da-np.abs(db)
    win = complete & (gap > TOL)
    ok, da, db, gap = complete[0], da[0], db[0], gap[0]
    ai, aj, bi, bj = ai[0], aj[0], bi[0], bj[0]

    def alarm(v):
        return v > 0 if margin else v >= 0

    threshold = ok & alarm(ai) & ~alarm(aj) & ~alarm(bi) & (alarm(bj) == opposite)
    outcomes = dict(primary=win[0], tie=ok & (np.abs(gap) <= TOL),
                    missing=~ok, loss=ok & (gap < -TOL), four_correct=threshold,
                    a_rises=ok & (da > TOL), i_positive=ok & (da-db > TOL),
                    rank_blocked=ok & (ai-bi > TOL))
    if opposite:
        outcomes.update(b_falls=ok & (db < -TOL), rank_other=ok & (bj-aj > TOL))
    else:
        # Keep observed false warnings even if another corner has no score.
        outcomes.update(b_any_alarm=alarm(bi) | alarm(bj),
                        b_both_quiet=np.isfinite(bi) & np.isfinite(bj)
                        & ~alarm(bi) & ~alarm(bj))
    continuous = dict(delta_a=da, delta_b=db, abs_delta_b=np.abs(db), interaction=da-db)
    return outcomes, win.mean(axis=0), continuous


def _reduce(index, values):
    """Return sorted keys and equal means of child rows within each key."""
    keys, inv, counts = np.unique(index, return_inverse=True, return_counts=True)
    sums = np.zeros((len(keys), values.shape[1]), dtype=np.float64)
    np.add.at(sums, inv, values)
    return keys, sums/counts[:, None], counts


def _summary(s, rect, opposite, margin, scenes, population):
    g, p = rect[:2]
    outcomes, permuted, continuous = _scores(s, rect, opposite, margin)
    keys = [*outcomes, 'permuted']
    counts = {k: int(x.sum()) for k, x in outcomes.items()}
    values = np.column_stack([*outcomes.values(), permuted])
    pairs, pair_means, n_rect = _reduce(3*g+p, values)
    groups, group_means, n_pairs = _reduce(pairs//3, pair_means)
    units, scene_means, n_groups = _reduce(scenes[groups], group_means)
    n = dict(rectangles=len(g), pairs=len(pairs), groups=len(groups),
             scenes=len(units), population_pairs=population)

    def brief(row):
        return {k: float(row[keys.index(k)]) for k in
                ('primary', 'permuted', 'tie', 'missing', 'four_correct')}

    summary = dict(n=n, counts=counts, rate=dict.fromkeys(keys),
                   by_scene=[dict(scene=int(u), groups=int(c), **brief(v))
                             for u, v, c in zip(units, scene_means, n_groups)],
                   by_group=[dict(group=int(u), scene=int(scenes[u]), pairs=int(c), **brief(v))
                             for u, v, c in zip(groups, group_means, n_pairs)],
                   by_pair=[dict(group=int(u//3), pair=int(u % 3), rectangles=int(c), **brief(v))
                            for u, v, c in zip(pairs, pair_means, n_rect)])
    if len(units):
        summary['rate'] = dict(zip(keys, scene_means.mean(axis=0).tolist()))
    # Signed score differences are descriptive only. Report the unweighted
    # complete-case denominator explicitly, never replacing missing scores.
    ok = ~outcomes['missing']
    summary['complete_rectangle_means'] = dict(
        n=int(ok.sum()), **{k: float(v[ok].mean()) if ok.any() else None
                            for k, v in continuous.items()})
    return summary


def evaluate(scores, labels, gate, scenes, *, margin=False):
    """Input [groups, 3, 34]. Labels FREE=0, BLOCK=1, CONTACT=2, gate=static_safe.

    Alarm on logit >= 0, or oriented penetration margin > 0 in metres.
    NaN denotes unresolved. The absolute 1e-9 tolerance applies to comparisons
    of raw differences only. Empty panels have null rates, never zero wins.
    """
    s, y, gate = map(np.asarray, (scores, labels, gate))
    if (s.shape != (len(scenes), 3, 34) or y.shape != s.shape or gate.shape != s.shape
            or s.dtype != np.float64 or y.dtype.kind not in 'iu' or gate.dtype != bool
            or np.isinf(s).any() or not np.isin(y, [0, 1, 2]).all()):
        raise ValueError('invalid C9 arrays')
    ids = {}
    units = np.asarray([ids.setdefault(k, len(ids)) for k in scenes], dtype=int)
    y = y.astype(np.int8)
    left, right = (y[:, col, 0] for col in PAIRS.T)
    n_change = int((((left == 0) & (right == 1)) | ((left == 1) & (right == 0))).sum())
    n_free = int(((left == 0) & (right == 0)).sum())
    result = {}
    for name, rect, opposite in _rectangles(y, gate):
        population = n_change if name in ('a0', 'a0_reverse') else 3*len(scenes)
        if name == 'reverse_a0_free':
            population = n_free
        result[name] = _summary(s, rect, opposite, margin, units, population)
    return result
