"""M29b. OUT DATA LEVERAGE MODEL FIT SEGMENT. Freeze positions before dense returns."""
import sys
from pathlib import Path

import numpy as np

from . import leverage as lev, reply_pixels as reader
from .leverage import check, digest, seal

L = '52ca9ac5872e624a56eea1560c3e52a7f5d4b4d77e85fdb423df049c9750cbaa'
sh = lev.pl.ch.sh
alt = lev.pl.ch.alt
TIMES = np.array([[47, 45, 43], [41, 39, 37], [33, 30, 27]])


def corners(point, k, step):
    """Use the same floor rule as M20. No clipping outside the recorded field."""
    p = point @ k.T
    if p[2] <= 0:
        return None
    offset = step//2
    x, y = np.floor((p[:2]/p[2]-offset)/step).astype(int)
    if not (0 <= x < 624//step-1 and 0 <= y < 360//step-1):
        return None
    return np.asarray([(step*(y+j)+offset, step*(x+i)+offset)
                       for j, i in ((0, 0), (0, 1), (1, 0), (1, 1))], np.int64)


def line(p, q, tick):
    t = TIMES[tick]
    a, b = sh.ENDPOINT[tick:tick+2]
    v = ((a-t)/(a-b))[:, None]
    return p+(q-p)*v


def alternative_pair(current, past, k, depth, action, code):
    left_ok, left = alt.neighborhood(past[2:3], k, depth[36])
    right_ok, right = alt.neighborhood(past[3:4], k, depth[24])
    check(left_ok[0] and right_ok[0] and 0 <= code < 16, 'M23 endpoint')
    p, q = left[0, code//4], right[0, code % 4]
    near, unknown = alt.check_middle(((p+q)*.5)[None], k, depth[30])
    proposal = past.copy()
    proposal[2:] = p, q
    hit = sh.support(current[None], proposal[:, None], action, np.ones((34, 1), bool))
    return p, q, (near | unknown)[0] & hit[2, :, 0]


def select(base, lo4, hi, face):
    return (lo4 < .5) & (hi >= .5) & ~face & np.isfinite(base)


def positions(fz, model, z, sg, obs, arm, aid):
    ids = fz['ids']
    low, high, base, face, remove, rank = [fz[arm+'_'+s] for s in
        ('lo4', 'hi', 'base', 'face', 'selected', 'rank')]
    eligible = select(base, low, high, face)
    chosen = np.where(base[..., None] >= .5, remove, rank)
    changes = {}
    for r, keep, original, code in zip(*(model[arm+'_'+k] for k in
                                         ('rows', 'support', 'base', 'code')), strict=True):
        changes[tuple(map(int, r[:3]))] = bool(keep), bool(original), int(code)
    delta, hit = (z[arm+'_6801_'+k] for k in ('delta', 'hit'))
    flagged, contest = sg[arm+'_6801_flags'][:, 0], sg[arm+'_contest']
    check(np.array_equal(ids, sg['ids']) and np.array_equal(ids, model['ids']), 'order')
    output = []
    for i in np.flatnonzero(eligible.any(1)):
        h = ids[i]
        sites = np.unique(chosen[i][eligible[i]])
        sites = sites[sites >= 0]
        k, depth, action = [obs[key][h].astype(float) for key in ('k', 'z', 'action')]
        y, x = np.divmod(sites, 52)
        uv = np.stack([12*x+6, 12*y+6, np.ones_like(x)], -1)
        point = (uv @ np.linalg.inv(k).T)*depth[48, y, x, None]
        past = np.concatenate([point[None], point[None]+delta[h, ::-1][:, sites].astype(float)])
        parts = sh.support(point, past, action, hit[h][:, sites])
        for a in np.flatnonzero(eligible[i]):
            for order, site in enumerate(chosen[i, a]):
                if site < 0:
                    continue
                j = np.searchsorted(sites, site)
                key = (h, a, site)
                check(hit[h, a, site], 'proposed position')
                used = parts[:, a, j].copy()
                if key in changes:
                    kept, retained, code = changes[key]
                    check(kept and contest[i, a] and used[2] and flagged[i, 2, site], 'kept row')
                    used &= ~flagged[i, :, site]
                    check(retained == used.any(), 'remaining M23 intervals')
                    p, q, valid = alternative_pair(point[j], past[:, j], k, depth, action, code)
                    if valid[a]:
                        output.append(([aid, h, a, site, order, 2, code], line(p, q, 2)))
                    check(valid[a] or retained, 'M23 retained no support')
                elif contest[i, a]:
                    check(not (used & flagged[i, :, site]).any(), 'unrecorded conflict')
                for t in np.flatnonzero(used):
                    output.append(([aid, h, a, site, order, t, -1],
                                   line(past[t, j], past[t+1, j], t)))
                # Never treat a precision-ambiguous segment assignment as removable.
                if not parts[:, a, j].any():
                    output.append(([aid, h, a, site, order, -1, -1], np.zeros((3, 3))))
    return output


def addresses(rows, xyz, obs):
    # axes: on-time fine, wrong clock fine, already known coarse.
    query = np.full((3, len(rows), 3, 4, 4), -1, np.int32)
    for j, (_, h, _, _, _, tick, _) in enumerate(rows):
        if tick < 0:
            continue
        for m, point in enumerate(xyz[j]):
            for mode, step in enumerate((1, 1, 12)):
                pos = corners(point, obs['k'][h].astype(float), step)
                if pos is not None:
                    t = TIMES[tick, 2-m if mode == 1 else m]
                    query[mode, j, m, :, :2] = (h, t)
                    query[mode, j, m, :, 2:] = pos
    return query


def main(out, data, frozen, model, fit, segment):
    with lev.load(out, frozen, L) as fz, lev.load(out, model, lev.fs.PINS['model']) as old, \
            lev.load(out, fit, lev.fs.PINS['fit']) as z, lev.load(out, segment, alt.SEGMENT) as sg:
        ids = fz['ids']
        obs = reader._public(data, ids)
        result = [row for aid, arm in enumerate(lev.ARMS)
                  for row in positions(fz, old, z, sg, obs, arm, aid)]
    rows, points = map(np.asarray, zip(*result, strict=True))
    check(np.isfinite(points).all() and len(np.unique(rows, axis=0)) == len(rows), 'proposals')
    q = addresses(rows, points, obs)
    files = {'cases.npz': lev.pl.ch.tr.signature_targets.save(
        out, 'cases.npz', ids=ids, rows=rows, xyz=points, query=q)}
    seal(out, script=digest(Path(__file__)), frozen=L, files=files, arms=lev.ARMS,
         times=TIMES.tolist(), histories=len(np.unique(rows[:, 1])),
         counts=[dict(rows=int((rows[:, 0] == i).sum()),
                      candidates=len(np.unique(rows[rows[:, 0] == i, 1:3], axis=0)))
                 for i in range(3)])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
