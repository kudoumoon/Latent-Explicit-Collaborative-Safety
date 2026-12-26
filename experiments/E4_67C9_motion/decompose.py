"""Evaluator-only C9-D attribution from a frozen crossed logit table.

For each history pair, h blocks a and k is free. History rows select
geometry and columns select the contents at those same addresses. T is
the mean content contrast at both geometries. G is the mean geometry
contrast with both contents. T + G equals the diagonal contrast.
I is half the difference between the two content contrasts. It diagnoses
endpoint dependence and must never be added as a third contribution.
"""
import numpy as np

from .metrics import TOL, _rectangles, _reduce


def _components(s, rect):
    g, _, h, k, a, b = rect
    actions = np.stack((a, b))
    hh = s[g, h, h, actions]
    hk = s[g, h, k, actions]
    kh = s[g, k, h, actions]
    kk = s[g, k, k, actions]
    left, right = hh - hk, kh - kk
    original = hh - kk
    t = .5 * (left + right)
    geometry = .5 * ((hh - kh) + (hk - kk))
    if not np.allclose(original, t + geometry, rtol=0, atol=1e-10):
        raise ValueError('diagonal contrast reconstruction')
    return dict(original=original, T=t, G=geometry, I=.5 * (left - right),
                T_blocked_geometry=left, T_free_geometry=right)


def _summarize(component, rect, scenes):
    a, b = component
    gap = a - np.abs(b)
    primary = gap > TOL
    reverse = -a - np.abs(b) > TOL
    events = dict(primary=primary, tie=np.abs(gap) <= TOL, loss=gap < -TOL,
                  reverse=reverse, changed=(np.abs(a) > TOL) | (np.abs(b) > TOL))
    metrics = dict(**events, advantage=primary.astype(float) - reverse,
                   a=a, b=b, a_minus_b=a-b, abs_a=np.abs(a), abs_b=np.abs(b),
                   abs_a_minus_b=np.abs(a-b))
    g, p = rect[:2]
    values = np.column_stack(list(metrics.values()))
    pairs, pair_means, _ = _reduce(3*g+p, values)
    groups, group_means, _ = _reduce(pairs//3, pair_means)
    units, panel, _ = _reduce(scenes[groups], group_means)
    n = dict(rectangles=len(g), pairs=len(pairs), groups=len(groups),
             scenes=len(units), population_pairs=3*len(scenes))
    mean = dict.fromkeys(metrics)
    leave = dict.fromkeys(metrics)
    if len(units):
        mean = dict(zip(metrics, panel.mean(axis=0).tolist()))
    if len(units) > 1:
        minus_one = (panel.sum(axis=0)-panel)/(len(units)-1)
        leave = dict(zip(metrics, np.stack((minus_one.min(axis=0),
                                            minus_one.max(axis=0)), axis=1).tolist()))
    # Count a scene if any rectangle changes, even if signed effects cancel.
    changed = panel[:, list(metrics).index('changed')] > 0
    sign = panel[:, list(metrics).index('advantage')]
    counts = {name: int(event.sum()) for name, event in events.items()}
    census = dict(changed=int(changed.sum()), positive=int((sign > TOL).sum()),
                  negative=int((sign < -TOL).sum()), neutral=int((np.abs(sign) <= TOL).sum()))
    return n, dict(counts=counts, mean=mean, leave=leave, scenes=census)


def decompose(s, y, gate, scenes):
    """Aggregate only eligible main rectangles in original action order.

    s has axes [parent, geometry, content, action]. All cells are required,
    including off-diagonal controls. Labels and static gates match metrics.
    All means and leave-one-scene-out ranges use the main panel hierarchy.
    reverse denotes -a > |b| with tolerance, advantage subtracts its rate
    from the primary rate. No identifiers or per-history scores are returned.
    """
    s, y, gate = map(np.asarray, (s, y, gate))
    shape = (len(scenes), 3, 34)
    if (s.shape != (len(scenes), 3, 3, 34) or s.dtype != np.float64
            or not np.isfinite(s).all() or y.shape != shape or gate.shape != shape
            or gate.dtype != bool or y.dtype.kind not in 'iu' or not np.isin(y, [0, 1, 2]).all()):
        raise ValueError('invalid crossed logits, labels or static gates')
    ids = {}
    group_scene = np.asarray([ids.setdefault(k, len(ids)) for k in scenes], dtype=int)
    rect = next(r for key, r, _ in _rectangles(y.astype(np.int8), gate) if key == 'main')
    terms = {}
    with np.errstate(over='raise', invalid='raise'):
        for name, component in _components(s, rect).items():
            n, terms[name] = _summarize(component, rect, group_scene)
    return dict(n=n, terms=terms)
