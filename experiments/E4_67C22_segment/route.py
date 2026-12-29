"""C22-C. Carry forward only those physical alternatives reachable from the first scan."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from wms.safemove import require
from wms.segment_certificate import live_cells, select_boundary
from . import segment as seg

K = (4, 16, 64, 112)
TAGS = ('spread', 'end', 'near', 'alarm', 'address', 'H', 'E', 'opposite_H')


def reachable(grid, initial, now, displacement, half):
    require(0 <= displacement and half > 0 and np.isfinite(grid).all(), 'reachability')
    active = np.zeros(len(grid), bool)
    if initial.any() and now.any():
        distance, _ = cKDTree(grid[initial]).query(grid[now], k=1, workers=1)
        active[now] = distance <= displacement+2*half+1.e-9
    return active


def propagate(axis, j, q, sampled, cols, xyz):
    e = seg.expiry
    x, y = e.masks()[:2]
    old = seg.possible(axis, cols, xyz) & live_cells(x, y, seg.d.LENGTHS[j], e.FREE, seg.b.V, 0., q)
    fresh = seg.necessary(j, q, sampled)
    return reachable(np.column_stack((x, y)), old, fresh, sampled*seg.b.V, e.HALF)


def plan_columns(core, missing, focus, budget):
    chosen = core if not missing and len(core) <= budget else np.array([], int)
    theta = seg.b.THETA
    if not len(focus):
        return seg.cover.complete(theta, chosen, budget)
    distance = np.min(abs(theta[:, None]-np.array(focus)), 1)
    distance[chosen] = np.inf
    close = np.argsort(distance, kind='stable')[:budget-len(chosen)]
    return np.concatenate([chosen, close])


def priority(a, pred, i, s, j, xyz):
    axis = a['axes'][i, s]
    length = seg.d.LENGTHS[j]
    end = (length*axis)-seg.expiry.CAMERA
    goal = np.arctan2(*end)
    along = (xyz[:, :2] @ axis).clip(0., length)
    near = np.linalg.norm(xyz[:, :2]-along[:, None]*axis, axis=1).argmin()
    angle = np.arctan2(*(xyz[near, :2]-seg.expiry.CAMERA))
    targets = dict(spread=[], end=[goal], near=[angle])
    for mode in ('H', 'E', 'opposite_H'):
        address = a['ids'][i, s, pred[mode+'_rank'][i, s, j]]
        direction = np.arctan(((address % 26+.5)*32-416)/seg.d.K[0, 0])
        warning = [goal] if pred[mode+'_risk'][i, s, j] >= .5 else []
        targets[mode] = [direction]+warning
        if mode == 'H':
            targets['alarm'] = warning
            targets['address'] = [direction]
    return targets


def planner(start, observed, pred, xyz):
    q = np.where(start['initial'] == 'UNKNOWN',
                 select_boundary(start['grant'], seg.TICKS, 'latest'), -1.)
    sampled = np.where(q >= 0., q-.125, -1.)
    rows = np.argwhere(q >= 0.)
    require(len(rows) == 189 and xyz.shape == (108, 416, 3), 'history boundary')
    settings = [(memory, name, k) for k in K for memory in (False, True)
                for name in (TAGS if memory else ('spread', 'near', 'H'))]
    tables = {key: [] for key in settings}
    masks, stats = [], []
    for i, s, j in rows:
        tau, t = q[i, s, j], sampled[i, s, j]
        axis = tuple(observed['axes'][i, s])
        active = propagate(axis, j, tau, t, start['cols'][i], xyz[i])
        masks.append(np.packbits(active))
        interval, missing = seg.cover.endpoints(seg.b.incidence(axis), active, seg.ORDER)
        anchor = seg.ORDER[seg.cover.stab(interval)]
        plain, lost = seg.ideal(axis, j, tau, t)
        require(not lost and not missing and len(anchor) <= len(plain), 'coverage monotonicity')
        stats.append([seg.necessary(j, tau, t).sum(), active.sum(), len(plain), len(anchor)])
        targets = priority(observed, pred, i, s, j, xyz[i])
        for mem, tag, budget in settings:
            table = plan_columns(anchor if mem else plain, missing if mem else lost, targets[tag], budget)
            tables[mem, tag, budget].append(table)
    masks = np.stack(masks)
    requests = {}
    for mem, tag, k in settings:
        columns = np.stack(tables[mem, tag, k])
        require(columns.shape == (len(rows), k), 'equal query cost')
        item = dict(q=q, sampled=sampled, rows=rows, columns=columns, counts=np.array(stats))
        if mem:
            item['reachable'] = masks
        requests[('memory' if mem else 'plain')+f'_{tag}_{k}'] = item
    return requests


if __name__ == '__main__':
    seg.experiment(*map(Path, sys.argv[1:]), planner=planner)
