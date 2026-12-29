"""V4 reallocation after a common first view. No action permissions."""
import json
from pathlib import Path
import sys

import numpy as np

from .relook import (PATCHES, FEE, annotations, check, motion_basis, priorities,
                     projected, rays, reader, requests, review, score_action, csv_write)
from .score import digest

POLICY = ('geometry', 'point', 'fixed', 'update', 'motion', 'depth')


def pick(s, chosen, subset):
    coverage = s[:, chosen].max(1) if chosen else np.zeros(len(s))
    gain = np.maximum(s - coverage[:, None], 0.)
    priority = gain[subset].sum(0)
    order = np.lexsort((np.arange(s.shape[1]), -s.sum(0), -gain.sum(0), -priority))
    patch = next(int(i) for i in order if i not in chosen)
    return patch, float(priority[patch]), int(np.argmax(gain[:, patch]))


def execute(root, points, risks, out):
    y, x = np.divmod(np.arange(PATCHES), 52)
    yy, xx = np.indices((12, 12))
    rows = []
    for h, (folder, k, end) in enumerate(requests(root)):
        center, buy = reader(folder)
        basis = motion_basis(end)
        act = end @ basis
        ray = rays(12*x+6, 12*y+6, k, basis)
        initial = np.array([projected(z, ray, act).sum(1) for z in center])
        base = priorities(center, ray, act, risks[h], np.zeros((34, PATCHES)))
        for policy in POLICY:
            chosen = []
            unknown = initial[-1] == 0
            for j in range(FEE):
                common = policy != 'point' and not chosen
                if common or policy == 'geometry':
                    s = base['geometry']
                elif policy == 'motion':
                    s = base['motion']
                else:
                    s = points[int(policy == 'depth')][h]
                focus = unknown if policy not in ('geometry', 'point') and j else np.ones(34, bool)
                patch, gain, trigger = pick(s, chosen, focus)
                tile = buy(patch)
                check(np.array_equal(tile[:, 6, 6], center[:, patch]), 'center consistency')
                directions = rays(12*x[patch]+xx, 12*y[patch]+yy, k, basis)
                counts = review(tile, directions, act)
                for d in range(34):
                    row = dict(h=h, d=d, method=policy, rank=j+1, patch=patch, trigger=trigger,
                               low=int(risks[h, d] < .5), unresolved=int(unknown[d]), gain=gain)
                    row.update({f'center{t}': int(n[d]) for t, n in zip((36, 42, 48), initial)})
                    row.update({key: int(value[d]) for key, value in counts.items()})
                    rows.append(row)
                if policy in ('update', 'motion', 'depth'):
                    unknown &= counts['extra48'] == 0
                chosen.append(patch)
    csv_write(out/'tickets.csv', rows)
    return rows


def summarize(rows, targets):
    tables = annotations(targets)
    danger = targets['y']
    contact = targets['contact']
    buckets = {}
    for policy in POLICY:
        seq = [r for r in rows if r['method'] == policy]
        check(len(seq) == 39*34*4, 'receipts')
        cell = {}
        for field in ('patch', 'unresolved', 'low', 'gain'):
            cell[field] = np.array([r[field] for r in seq]).reshape(39, 4, 34)
        scores = [score_action(seq[h*136+d:(h+1)*136:34], tables) for h, d in np.ndindex(39, 34)]
        cell.update({k: np.array([a[k] for a in scores], bool).reshape(39, 34) for k in scores[0]})
        buckets[policy] = cell
    baseline = buckets['fixed']
    results = {}
    for policy, cell in buckets.items():
        diff = (cell['patch'][:, :, 0] != baseline['patch'][:, :, 0])
        sets = [len(set(a)-set(b)) for a, b in zip(cell['patch'][:, :, 0], baseline['patch'][:, :, 0])]
        if policy not in ('point', 'geometry'):
            check(not diff[:, 0].any(), 'first query mismatch')
        found = danger & cell['sync_shared']
        low = cell['low'][:, 0].astype(bool)
        before = danger & baseline['sync_shared']
        gain, loss = found & ~before, before & ~found
        count = np.count_nonzero
        groups = [dict(gain=int(count(a)), loss=int(count(b)), hit=int(count(c)))
                  for a, b, c in zip(*(m.reshape(13, 3, 34) for m in (gain, loss, found)))]
        results[policy] = dict(
            orders_changed=int(count(diff.any(1))), different=int(sum(sets)),
            histories_changed=int(count(sets)), gaps=cell['unresolved'].sum((0, 2)).tolist(),
            positive=(cell['gain'][:, 1:, 0] > 0).sum(0).tolist(),
            eligible=int(count(danger & cell['sync_eligible'])), hit=int(count(found)),
            gain=int(count(gain)), loss=int(count(loss)), low_hit=int(count(found & low)),
            low_eligible=int(count(low & danger & cell['sync_eligible'])),
            already_projected=int(count(found & cell['projected48_center'])),
            new_projected_block=int(count(danger & cell['projected48_added'])),
            new_projected_free=int(count(~danger & ~contact & cell['projected48_added'])),
            new_projected_contact=int(count(contact & cell['projected48_added'])),
            new_source=int(count(danger & cell['source_added'])),
            refuted_still_block=int(count(danger & cell['refuted'])), groups=groups)
    return results


def main(root, full, depth, target, out):
    points = []
    for filename in (full, depth):
        with np.load(filename) as pred:
            if not points:
                risks = pred['risk']
            value = pred['point'].astype(float).reshape(39, 34, PATCHES)
            check(np.isfinite(value).all(), 'point scores')
            points.append(np.exp(-np.logaddexp(0., -value)))
    rows = execute(root, points, risks, out)
    with np.load(target) as labels:
        result = summarize(rows, labels)
    files = {p.name: digest(p) for p in (full, depth, target, out/'tickets.csv')}
    with (out/'done.json').open('x') as f:
        json.dump(dict(files=files, policies=result), f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
