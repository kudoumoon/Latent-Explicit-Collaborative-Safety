"""Per-commit physical and implicit utility. No candidate queries in this module."""
from collections import Counter

import numpy as np

from experiments.E4_67C2_local.geometry import check, ray
from experiments.E4_67C2_local.run import shift
from experiments.E4_67C8G_memory.depth import histogram

SLOT = 390
METHODS = ('recent', 'near', 'diverse', 'geo', 'joint', 'shift')
BUDGETS = (390, 780)
RECORD = np.dtype([('id', '<i8'), ('depth', '<f8', (32, 32)), ('hist', '<f8', 82),
                   ('pose', '<f8', (4, 4)), ('h', '<f8', 8), ('key', '<i8', 3),
                   ('priority', '<f8')])


def anchor(first):
    """Horizontal basis of the first old camera and gravity, independent of final pose."""
    v = first[:2, 2]
    check(np.linalg.norm(v) > 1e-8, 'heading')
    x, y = v/np.linalg.norm(v)
    result = np.eye(4)
    result[:2, :2] = [[y, -x], [x, y]]
    result[:3, 3] = -result[:3, :3] @ first[:3, 3]
    return result


def spatial(k, pose, centre, depth):
    """Dense measured surface, relative to the body axis at commit. No action input."""
    y, x = np.indices((480, 832))
    rays = ray(k, x, y).reshape(15, 32, 26, 32, 3).transpose(0, 2, 1, 3, 4)
    rays = rays.reshape(SLOT, 1024, 3)
    z = depth.reshape(SLOT, 1024)
    valid = z > 0
    xyz = (rays*z[..., None]) @ pose[:3, :3].T + pose[:3, 3]
    d = xyz-centre
    dist = np.sqrt((d[:, :, :2]**2).sum(2)+np.maximum(abs(d[:, :, 2])-.30, 0.)**2)
    dist[~valid] = np.inf
    idx = np.arange(SLOT), dist.argmin(1)
    best = 1/(.20+dist[idx])
    # Invalid blocks rank last in the explicit near and diversity policies.
    keys = np.floor(xyz[idx]/.20).astype(np.int64)
    h = histogram(depth)
    check(h.shape == (SLOT, 82), 'hist')
    cov = np.stack([(dist < edge).mean(1) for edge in (.2, .4, .8, 1.2, 1.5, 2., 3.)], 1)
    coarse = h[:, :80].reshape(SLOT, 8, 10).sum(2)
    rel = np.repeat((pose[:3, 3]-centre)[None, :], SLOT, 0)
    xy = np.column_stack((np.arange(SLOT) % 26, np.arange(SLOT)//26))
    features = np.column_stack((xy, rays.mean(1) @ pose[:3, :3].T, rel,
                                coarse, h[:, 80:], cov, best,
                                ((np.abs(d[:, :, 2]) < .5) & valid).mean(1)))
    return h, best, keys, features


def batch(k, poses, depth, h, offset):
    n = len(h)
    check(n == len(poses)*SLOT == len(depth) and h.shape == (n, 8), 'batch')
    records = np.zeros(n, dtype=RECORD)
    records['id'] = offset+np.arange(n)
    records['h'], records['depth'] = h, depth
    geo = []
    for j, pose in enumerate(poses):
        cell = records[j*SLOT:(j+1)*SLOT]
        cell['pose'] = pose
        hist, best, keys, u = spatial(k, pose, poses[-1, :3, 3], cell['depth'])
        cell['hist'], cell['key'], cell['priority'] = hist, keys, best
        geo.append(np.column_stack((u, np.full(SLOT, j))))
    return records, np.concatenate(geo)


def credits(count):
    seen = count > 0
    check(seen.shape[0] == 34 and not seen[1].any(), 'training STOP')
    return (seen/np.maximum(seen.sum(1, keepdims=True), 1)).sum(0)/33


def fit(x, y, weights):
    check(abs(weights.sum()-1) < 1e-10 and np.isfinite(x).all(), 'fit')
    centre, baseline = weights @ x, weights @ y
    delta = x-centre
    scale = np.sqrt(weights @ (delta**2))
    keep = scale > 1e-12
    design = delta[:, keep]/scale[keep]
    wt = weights*design.T
    coef = np.linalg.solve(wt @ design+.01*np.eye(keep.sum()), wt @ (y-baseline))
    slope = np.zeros(x.shape[1])
    slope[keep] = coef/scale[keep]
    return np.r_[slope, baseline-centre @ slope]


def utility(geo, h, models):
    def score(x, name):
        beta = models[name]
        return x @ beta[:-1]+beta[-1]

    return dict(geo=score(geo, 'geo'), joint=score(np.column_stack((geo, h)), 'joint'),
                shift=score(np.column_stack((geo, shift(h))), 'joint'))


def select(prev, new, policy, capacity, prediction):
    """Only previously retained rows can compete with an incoming commit."""
    check(policy in METHODS and 0 < capacity <= len(new), 'budget')
    pending = new.copy()
    if policy in ('geo', 'joint', 'shift'):
        pending['priority'] = prediction[policy]
    pooled = np.concatenate((prev, pending))
    ids, p = pooled['id'], pooled['priority']
    check(len(np.unique(ids)) == len(ids) and np.isfinite(p).all(), 'pool')
    if policy == 'recent':
        order = np.lexsort((ids, -(ids//SLOT)))
    else:
        order = np.lexsort((ids, -p))
        if policy == 'diverse':
            ranks = np.empty(len(pooled), dtype=np.int64)
            used = Counter()
            for j in order:
                key = tuple(pooled['key'][j])
                ranks[j] = used[key] if p[j] > 0 else len(order)
                used[key] += 1
            order = np.lexsort((ids, -p, ranks))
    take = order[:capacity]
    return pooled[take[np.argsort(ids[take])]].copy()
