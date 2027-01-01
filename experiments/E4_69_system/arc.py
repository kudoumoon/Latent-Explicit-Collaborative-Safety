"""C8. Additional bounded geometry on the original paid C7 observations."""
import json
import sys
from pathlib import Path

import numpy as np

from wms.paired_arc import paired
from . import focus as f
from .focus import c, d, seg, require


def revisit(rec, job, columns, depth):
    # Preserve every earlier decision, including speed-only passes.
    if rec['carry'] != 'UNKNOWN':
        return {}
    info, axis, _, past, _, active, _ = job
    t, q = rec['acquired'], rec['decision']
    theta = d.THETA[columns]
    now = d.CAMERA+depth[:, None]*np.column_stack((np.sin(theta), np.cos(theta)))
    xyz = np.column_stack((now, np.ones(len(now))))
    mask = active & seg.possible(tuple(axis), columns, xyz)
    require(int(mask.sum()) == rec['cells'] > 0, 'ray ledger')
    x, y = seg.expiry.masks()[:2]
    cells = x[mask, None]*axis+y[mask, None]*np.array([-axis[1], axis[0]])
    a, b = paired(past, now, d.CAMERA, t)
    return {arm: c.tc.certify(a, b, cells, seg.expiry.HALF, info['length']*axis, t, q, bound)
            for arm, bound in c.ARMS.items() if arm != 'stale'}


def update(rec, proofs, arm):
    original, contact = f.combine(rec, arm)
    if not proofs:
        return original, contact
    added, tag = f.combine(dict(carry='UNKNOWN', arms=proofs), arm)
    require(original == added or 'UNKNOWN' in (original, added), 'decision conflict')
    return (added if original == 'UNKNOWN' else original), (contact or tag)


def score(out, records, proofs, start, plan, folder):
    truth = seg.replay.load(folder, d.B1, 'scores', ('gap', 'stopped'))
    report, rows = {}, []
    for branch, scene in enumerate(d.SCENES):
        labels = d.labels(truth['gap'][branch])
        report[scene] = {}
        for arm in ('speed', 'bounded', 'gentle', 'linear'):
            base = start['initial'].copy()
            state = base.copy()
            count = 0
            for r, (i, side, j) in enumerate(plan['rows']):
                k = i, side, j
                rec = records[branch][r]
                base[k], _ = f.combine(rec, arm)
                state[k], contact = update(rec, proofs[branch][r], arm)
                count += int(contact)
                require(not contact or labels[k] == 'CONTACT', 'incorrect contact')
                require(base[k] == 'UNKNOWN' or base[k] == state[k], 'lost judgment')
                rows.append(dict(scene=scene, history=i, side=side, prefix=j, arm=arm,
                                 truth=labels[k], prior=base[k], state=state[k], contact=int(contact)))
            changed = state != base
            report[scene][arm] = dict(prior=d.table(labels, base), counts=d.table(labels, state),
                    certificates=count, changes=int(changed.sum()),
                    by_layout=changed.reshape(12, -1).sum(1).tolist())
    d.save_csv(out/'cases.csv', rows)
    d.dump(out/'summary.json', report)
    require(all(not (r['state'] == 'PASS' and r['truth'] == 'PENETRATION')
                and not (r['state'] == 'REJECT' and r['truth'] != 'PENETRATION') for r in rows),
            'unsafe arc')
    print('checked', len(rows), 'review outcomes')


def main(out, folder, fresh, parent):
    start = seg.replay.load(folder, d.B1, 'start', ('initial', 'axes', 'grant', 'cols'))
    fields = ('q', 'sampled', 'columns', 'rows')
    raw = seg.replay.load(folder, d.B1, 'requests', ['live__'+k for k in fields])
    plan = {k: raw['live__'+k] for k in fields}
    source = seg.replay.load(fresh, seg.b.NEW, 'measurement', ('wide', 'axes'))
    require(np.array_equal(start['axes'], source['axes']), 'old axes')
    old = np.take_along_axis(source['wide'], start['cols'][..., None], axis=1)
    jobs = d.contracts(start, plan, old)
    require(d.digest(parent/'payload.sha256') == 'c5f63616b1ed2c2c6468f42634974169dc47c137266eff92f2772459865638ce', 'C7 payments')
    records = json.loads((parent/'predictions.json').read_text())
    with np.load(parent/'order.npz') as data:
        require(np.array_equal(data['rows'], plan['rows']), 'same order')
        cols = data['cols']
    with np.load(parent/'readings.npz') as data:
        depths = data['depth']
    proofs = [[revisit(rec, job, col, z)
               for rec, job, col, z in zip(frame, jobs, cols, depth, strict=True)]
              for frame, depth in zip(records, depths, strict=True)]
    d.dump(out/'predictions.json', proofs)
    score(out, records, proofs, start, plan, folder)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
