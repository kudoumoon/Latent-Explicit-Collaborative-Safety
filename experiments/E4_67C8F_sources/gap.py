"""Frozen readout interventions on g = R2 - R1. Physical masks enter only exchange."""
from collections import defaultdict

import numpy as np

from experiments.E4_67C2_local.run import check, shift
from experiments.E4_67C8B_sources.measure import agrees
from experiments.E4_67C8D_channels.measure import frozen_scores


def _gap(h):
    check(h.ndim == 2 and h.shape[1] == 8 and h.dtype.kind == 'f'
          and len(h) > 0 and len(h) % 390 == 0, 'history grid')
    check(np.isfinite(h).all() and not h[:, 3:].any(), 'active response columns')
    return h[:, 1]-h[:, 0]


def variants(h):
    """Remove the gap with two anchors, or misregister only the gap within each slot."""
    gap = _gap(h)
    anchor, midpoint, shifted = (h.copy() for _ in range(3))
    anchor[:, 1] = h[:, 0]
    midpoint[:, :2] = h[:, :2].mean(axis=1, keepdims=True)
    shifted[:, 1] = h[:, 0]+shift(gap[:, None])[:, 0]
    return dict(anchor=anchor, midpoint=midpoint, shift_gap=shifted)


def _matched(d, support):
    """Ascending, one-to-one, exact matches. A paired move must match both queries."""
    pools = defaultdict(list)
    for j in np.flatnonzero(d[0].sum(1) > 0):
        key = (j//390, *d[:, j, :3].ravel())
        if not support[j]:
            pools[key].append(j)
    positive = np.zeros_like(support)
    control = np.zeros_like(support)
    # Consume the smallest available address in each pool first.
    for pool in pools.values():
        pool.reverse()
    for j in np.flatnonzero(support):
        key = (j//390, *d[:, j, :3].ravel())
        if pools[key]:
            positive[j] = True
            control[pools[key].pop()] = True
    check(positive.sum() == control.sum() and not (control & support).any(), 'controls')
    return positive, control


def exchange(old, new, actions, support):
    """Return loss of cross-history logit gain when restoring the old gap at given sites.

    The first action defines the direct-witness mask. Identical addresses are
    restored for both actions. All reductions use the full live domain.
    """
    idx = np.asarray(actions)
    check(idx.ndim == 1 and len(idx) in (1, 2) and idx.dtype.kind in 'iu'
          and len(np.unique(idx)) == len(idx) and ((idx >= 0) & (idx < 34) & (idx != 1)).all(),
          'non-STOP actions')
    h = new['h']
    support = np.asarray(support)
    check(support.shape == (len(h),) and support.dtype.kind == 'b', 'witness mask')
    check(old['h'].shape == h.shape and all(np.array_equal(old[k], new[k])
          for k in ('d', 'cam', 'bias')), 'matched histories')
    d = new['d'][idx]
    check(d.shape == (len(idx), len(h), 8) and not d[:, :, 3:].any() and
          (d >= 0).all() and np.equal(d, np.floor(d)).all(), 'three-bin projection')
    before, after = _gap(old['h']), _gap(h)
    weight = d.sum(2)
    q2 = np.divide(d[:, :, 1], weight, out=np.zeros_like(weight, dtype=float), where=weight > 0)

    def score(field):
        logits, _, source = frozen_scores(field, new['cam'], new['d'], new['bias'])
        return logits[idx], source[idx]

    low, _ = score(old['h'])
    high, source = score(h)

    def restore(mask):
        field = h.copy()
        field[mask, 1] = h[mask, 0]+before[mask]
        changed, local = score(field)
        expected = source-q2*(after-before)*mask
        agrees(local, expected)
        drop = high-changed
        agrees(drop, np.logaddexp.reduce(source, axis=1)-np.logaddexp.reduce(expected, axis=1))
        return dict(n=int(mask.sum()), q2=(q2[:, mask] > 0).sum(1).tolist(), drop=drop.tolist())

    matched, control = _matched(d, support)
    n = int(matched.sum())
    return dict(delta=(high-low).tolist(), all=restore(np.ones_like(support)),
                support=restore(support), matched=restore(matched) if n else None,
                control=restore(control) if n else None, matched_n=n,
                unmatched=int(support.sum())-n)
