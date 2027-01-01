"""M46. Local review on the observed history and a separate rotated future."""

import numpy as np

from . import choice as ch


def _endpoint(past, tick, k, depth, addr, score):
    """Choose one observed endpoint per site, shared across candidate actions."""
    n = past.shape[1]
    if tick == 0:
        return past[0], np.zeros(n, int), np.ones(n, bool)
    valid, points = ch.alt.neighborhood(past[tick], k, depth[ch.sh.ENDPOINT[tick]])
    code = np.full(n, -1, int)
    selected = np.zeros_like(past[tick])
    rows = np.flatnonzero(valid)
    if len(rows):
        v = points[rows] @ k.T
        uv = (v[..., :2] / v[..., 2:] - 6.) / 12.
        ch.check(np.allclose(uv, np.rint(uv), atol=1.e-9, rtol=0.), 'endpoint address')
        x, y = np.rint(uv).astype(int).transpose(2, 0, 1)
        target = y * depth.shape[-1] + x
        logits = score[3 - tick, rows]
        ch.check((np.isfinite(logits) | np.isneginf(logits)).all(), 'endpoint logits')
        match = addr[rows, :, None] == target[:, None, :]
        ready = (match & np.isfinite(logits[..., None])).any((1, 2))
        use = rows[ready]
        if len(use):
            prob = ch.conditional(addr[use], logits[ready], target[ready])
            code[use] = prob.argmax(-1)
            selected[use] = points[use, code[use]]
    return selected, code, code >= 0


def _penetrates(start, end, tick, frame, commands):
    t, stop = ch.sh.sweep.TIMES[tick:tick + 2]
    dist, _ = ch.sh.sweep._piece(start @ frame, end @ frame, commands, t, stop,
                                 True, False, False)
    return np.sqrt(dist.T) - ch.sh.RADIUS < -.001


def revise(hit, point, delta, rotation, depth, k, actions, contested, addr, score, prior,
           ties=False, audit=None):
    """Return retained support, unresolved support and [action, site, tick, code].

    Delta, rotation and logits use frame order 24, 36, 42. Tick 0 begins at
    the fixed current point. An incomplete choice has code -1. The upper
    bound is low | uncertain. A missing middle observation follows M23's
    non-exclusion rule, separately counted over resolvable disputed rows.
    """
    low, uncertain = hit.copy(), np.zeros_like(hit)
    empty = np.empty((0, 4), int)
    if audit is not None:
        audit.update(unknown_no_hit=0, unknown_mid=0)
    loc = np.flatnonzero(hit[contested].any(0))
    if not len(loc):
        return low, uncertain, empty

    xyz = point[loc].astype(float)
    offsets = delta[::-1, loc].astype(float)
    past = np.concatenate((xyz[None], xyz[None] + offsets))
    matrices = np.concatenate((np.eye(3)[None], rotation[::-1]))
    future = np.concatenate((xyz[None], xyz[None] - offsets @ matrices[1:].swapaxes(1, 2)))
    basis = ch.sh.motion_basis(actions)
    frame = np.column_stack((basis, np.cross(basis[:, 0], basis[:, 1])))
    commands = actions @ basis
    original = hit[:, loc]
    parts = np.stack([_penetrates(future[t], future[t + 1], t, frame, commands) & original
                      for t in range(3)])
    flags = ch.sh.tests(past, depth, k, parts, prior[loc])['joint']
    affected = parts & flags[:, None] & contested[None, :, None]
    if not affected.any():
        return low, uncertain, empty

    # Preserve unassigned hits and any independent, unchallenged interval.
    kept = ch.sh.retain(original, parts, flags) | (original & ~contested[:, None])
    unresolved = np.zeros_like(original)
    records = []
    for t, mask in enumerate(affected):
        sites = np.flatnonzero(mask.any(0))
        if not len(sites):
            continue
        idx = loc[sites]
        inputs = past[:, sites], k, depth, addr[idx], score[:, idx]
        left, a, left_ok = _endpoint(inputs[0], t, *inputs[1:])
        right, b, right_ok = _endpoint(inputs[0], t + 1, *inputs[1:])
        ready = left_ok & right_ok
        code = np.where(ready, 4 * a + b, -1)
        i, j = np.nonzero(mask[:, sites])
        records.append(np.column_stack((i, idx[j], np.full(len(i), t), code[j])))
        missing = sites[~ready]
        unresolved[:, missing] |= mask[:, missing]
        if not ready.any():
            continue
        pos = sites[ready]
        p, q = left[ready], right[ready]
        middle = .5 * (p + q)
        z = depth[ch.alt.MID[t]]
        near, unknown = ch.alt.check_middle(middle, k, z)
        valid = ch.robust(middle, k, z) if ties else near | unknown
        anchor = xyz[pos]
        start = anchor - (p - anchor) @ matrices[t].T
        end = anchor - (q - anchor) @ matrices[t + 1].T
        intersects = _penetrates(start, end, t, frame, commands)
        kept[:, pos] |= mask[:, pos] & intersects & valid
        if audit is not None:
            rows = mask[:, pos] & unknown
            audit['unknown_mid'] += int(rows.sum())
            audit['unknown_no_hit'] += int((rows & ~intersects).sum())
    low[:, loc] = kept
    uncertain[:, loc] = unresolved & ~kept
    ch.check(((low | uncertain) <= hit).all(), 'review added new support')
    return low, uncertain, np.concatenate(records)
