"""Scorer-side G9 feasibility audit, no predictions, no training or policy input."""
from pathlib import Path
import sys

import numpy as np

from .shared_points import load_points, point_stats
from .compare import PUBLIC, TARGET
from .feedback import digest, seal
from experiments.E4_68F_relations.score import check


def floor(patch, lo, hi):
    """Minimum mean distance to intervals when all points in a tile share an answer."""
    values = []
    for tile in np.unique(patch):
        left, right = lo[..., patch == tile], hi[..., patch == tile]
        best = np.median(np.concatenate((left, right), -1), -1, keepdims=True)
        values.append(np.maximum(np.maximum(left-best, best-right), 0.).mean(-1))
    return 1.e3*float(np.mean(values)) if values else None


def main(out, root, public, target):
    check(digest(public) == PUBLIC and digest(target) == TARGET, 'edition')
    with np.load(public) as p, np.load(target) as t:
        bank, valid, y = p['action'], p['valid'], t['y']
    data = load_points(root, range(13), bank, valid)
    parents = []
    for g, obj in data.items():
        part = point_stats(np.zeros((3, 34, 1560)), obj)
        keep = obj.covered
        for key, (lo, hi) in zip(('delta', 'double'), obj.bounds(), strict=True):
            part[key]['best_shared_mm'] = floor(obj.patch[keep], lo[..., keep], hi[..., keep])
        a = y[g*3:g*3+3]
        change = np.argwhere(a[:, None] & ~a[None, :])
        covered = active = 0
        for i, k, d in change:
            mask = (obj.upper[i, d] < -.001) & (obj.lower[k, d] > .001)
            check(mask.any(), 'missing identifying auxiliary point')
            covered += int((mask & keep).any())
            active += int((mask & keep & obj.center_active.all(0)).any())
        part.update(changes=len(change), with_center=covered, with_active_center=active)
        parents.append(part)
    counts = {k: sum(row[k] for row in parents) for k in (
        'points', 'patches', 'covered_points', 'covered_patches', 'missing_points', 'center_pixels',
        'active_center_points', 'active_center_patches', 'mixed_center_points', 'other_center_points',
        'changes', 'with_center', 'with_active_center')}
    check(counts['points'] == 5829 and counts['changes'] == 90, 'E data ledger mismatch')
    seal(out, public=PUBLIC, target=TARGET, counts=counts, parents=parents,
         scope='F3 development scorer audit of block-centre support. Not a model result.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
