"""M37. Replay fixed old world sites against withheld depth. OUT DATA P0 ROOT."""
from pathlib import Path
import sys

import numpy as np

from . import reply_pixels as reader, indirect_read as access
from .leverage import check, digest, seal
from .signature_targets import save

LABELS = ('unknown', 'agreement', 'far', 'near', 'mixed')
STAMP = (24, 36)


def grid():
    y, x = np.mgrid[12:360:12, 12:624:12]
    return np.column_stack((y.flatten(), x.flatten()))


def addresses():
    cell = grid()
    shift = np.array([(v, u) for v in (-1, 0, 1) for u in (-1, 0, 1)])
    offs = np.vstack([np.zeros((2, 2), int), shift])
    rc = cell[:, None, :] + offs
    times = np.broadcast_to([*STAMP, *([48]*9)], rc.shape[:2])
    return np.dstack([times, rc])


def relation(old, reply):
    """Closer measurements cannot contradict the old point. All units metres."""
    check(old.shape == (*reply.shape[:-1], 2) and reply.shape[-1] == 9
          and all(np.isfinite(x).all() and (x >= 0).all() for x in (old, reply)), 'depth')
    lo, hi = reply.min(-1, keepdims=True), reply.max(-1, keepdims=True)
    return np.select([(old == 0) | (lo == 0), (lo >= old-.020) & (hi <= old+.020),
                      lo > old+.020, hi < old-.020], [0, 1, 2, 3], default=4).astype(np.int8)


def geometry(cell, depth, k, actions):
    """Distance to the static sweep including start. Not a dynamic collision label."""
    rays = np.column_stack([cell[:, ::-1], np.ones(len(cell))]) @ np.linalg.inv(k).T
    _, s, v = np.linalg.svd(actions, full_matrices=False)
    check(s[1] > 1.e-6 and s[2] < 1.e-6 and depth.shape == (len(cell), 2), 'action axes')
    p = (rays @ v.T)[:, None, :]*depth[..., None]
    height = np.maximum(np.abs(p[..., 2])-.30, 0.)
    a = actions @ v[:2].T
    dot = p[..., :2] @ a.T
    den = (a*a).sum(1)
    u = np.clip(np.divide(dot, den, out=np.zeros_like(dot), where=den > 0), 0., 1.)
    dd = (p[..., :2]**2).sum(-1) + height**2
    return np.sqrt(np.maximum(0., dd[..., None]+u*(u*den-2*dot))), u


def panel(x, ids, old):
    dist, time = [], []
    for h, z in zip(ids, old, strict=True):
        d, t = geometry(grid(), z, x['k'][h], x['action'][h])
        dist.append(d)
        time.append(t)
    return np.stack(dist), np.stack(time)


def tally(old, reply, dist):
    lab = relation(old, reply)
    results = {}
    for name, mask in [('all', np.ones_like(lab, bool)), ('intrusion', dist.min(-1) < .199),
                       ('original', dist[..., 0] < .199), ('vicinity', dist.min(-1) < .400)]:
        if name != 'all':
            mask &= old > 0
        vals = {}
        for j, label in enumerate(LABELS):
            chosen = mask & (lab == j)
            vals[label] = dict(points=int(chosen.sum()), sites=int(chosen.any(2).sum()),
                               histories=int(chosen.any((1, 2)).sum()))
        results[name] = vals
    return results


def main(out, data, p0, root):
    ids, x = access.public_inputs(data)
    rows, eligible = reader.expand.roster(p0, root)
    plan = addresses()
    t, y, u = plan.reshape(-1, 3).T
    check(len(set(zip(t, y, u))) == len(t) and not ((y % 12 == 6) & (u % 12 == 6)).any()
          and len(ids) == 162 and (ids[:39] == np.arange(39)).all(), 'precommitted pixels')
    values = []
    for i in ids:
        row = rows[i]
        z = reader._read_history(root, row, eligible[row['trial']], x, i, (t, y, u))
        values.append(z.reshape(plan.shape[:2]))
        if len(values) % 10 == 0:
            print('validated', len(values), flush=True)
    mat = np.stack(values)
    old, reply = mat[..., :2], mat[..., 2:]
    dist, _ = panel(x, ids, old)
    files = {n+'.npz': save(out, n+'.npz', ids=ids, depth=dep) for n, dep in
             [('old', old), ('reply', reply)]}
    groups = reply[:39].reshape(13, 3, -1)
    seal(out, script=digest(Path(__file__)), reader=digest(Path(reader.__file__)), files=files,
         parent=access.tr.wide.DATA, labels=LABELS, stats=tally(old, reply, dist),
         same_endpoint_f3=int((groups == groups[:, :1]).all((1, 2)).sum()),
         inputs=int(old.size), queries=int(reply.size//9), pixels=int(reply.size),
         scope='Train only. Static location seen through is not action safety or identity.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
