"""Fixed D4 near64 receipts. Blind suffix decisions are sealed before scoring."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68D_update import dynamic as d
from wms import track_certificate as tc
from wms.safemove import require
from wms.spatial import EPS

seg = d.seg
ARMS = {'speed': 'speed', 'bounded': .1, 'gentle': .02, 'linear': 0., 'stale': 'stationary'}
OLD = Path('docs/goal/E4_68D/d68live1.predictions.csv')


def infer(job, cols, depth):
    info, axis, _, old, _, active, _ = job
    xy = d.CAMERA + depth[:, None]*np.column_stack((np.sin(d.THETA[cols]), np.cos(d.THETA[cols])))
    xyz = np.column_stack((xy, np.ones(len(xy))))
    rem = seg.possible(tuple(axis), cols, xyz) & active
    t, q, length = (info[k] for k in ('acquired', 'decision', 'length'))
    x, y = d.coordinates(axis, xy)
    hit = (d.sweep(x, y, length, d.V, q, 1.).min()-d.V*t) < d.R
    require(not (hit and not rem.any()), 'opposed evidence')
    carry = 'REJECT' if hit else 'UNKNOWN' if rem.any() else 'PASS'
    result = dict(carry=carry, cells=int(rem.sum()), decision=q, acquired=t)
    if carry == 'UNKNOWN':
        a, b = seg.expiry.masks()[:2]
        cells = a[rem, None]*axis+b[rem, None]*np.array([-axis[1], axis[0]])
        past, now = [tc.disks(p, d.CAMERA) for p in (old, xy)]
        result['fits'] = [len(past), len(now)]
        result['arms'] = {name: tc.certify(past, now, cells, seg.expiry.HALF, length*axis,
                                           t, q, bound) for name, bound in ARMS.items()}
    return result


def scene_check(i, scene, side, j, axis, length):
    """Scoring side only. Verify all extra priors against the analytic generator."""
    from experiments.E4_67C22_segment import sensor
    world, velocity, action = sensor._action(i, scene, side, j)
    require(np.allclose(axis*length, action, rtol=0, atol=1e-12) and
            np.all((world.radii >= .008) & (world.radii <= .04)) and
            np.all(np.linalg.norm(velocity, axis=1) <= tc.SPEED+1e-12), 'shape or motion')
    for a in range(len(world.radii)):
        for b in range(a):
            gap = np.linalg.norm(world.centers[a]-world.centers[b])-world.radii[[a,b]].sum()
            require(gap-2*tc.SPEED >= tc.ISOLATION, 'separation bound')
    return sensor


def score(out, folder, start, plan, records):
    require(d.digest(OLD) == 'd4887028793e0ea2d11f4a24616ac9abdbf8da877f8e8f2b0677701855f5dc85', 'D ledger')
    with OLD.open() as stream:
        old = {(r['scene'], int(r['history']), int(r['side']), int(r['prefix'])): r
               for r in csv.DictReader(stream) if r['mode'] == 'near64'}
    require(len(old) == 567, 'D4 identities')
    truth = seg.replay.load(folder, d.B1, 'scores', ('gap', 'stopped'))
    summary, rows = {}, []
    for f, scene in enumerate(d.SCENES):
        labels = d.labels(truth['gap'][f])
        states = {k: start['initial'].copy() for k in ['carry', *ARMS]}
        summary[scene] = {}
        for r, (i, side, j) in enumerate(plan['rows']):
            k = i, side, j
            rec = records[f][r]
            q = rec['decision']
            parent = old[(scene, *k)]
            require(parent['carry'] == rec['carry'] and int(parent['left_carry']) == rec['cells']
                    and float(parent['decision']) == q and float(parent['acquired']) == rec['acquired'],
                    'D carry agreement')
            sensor = scene_check(i, scene, side, j, start['axes'][i, side], seg.d.LENGTHS[j])
            stopped = truth['stopped'][f][k][np.searchsorted(seg.TICKS, q)+1]
            require(abs(sensor.gap(i, scene, side, j)-truth['gap'][f][k]) < 1e-10
                    and abs(sensor.gap(i, scene, side, j, q)-stopped) < 1e-10
                    and stopped >= -EPS, 'continuous replay and braking')
            for arm, state in states.items():
                proof = rec.get('arms', {}).get(arm)
                state[k] = rec['carry'] if proof is None else proof['state']
                contact = proof is not None and proof['contact']
                if arm != 'stale' and contact:
                    require(labels[k] == 'CONTACT', 'invalid contact certificate')
                rows.append(dict(scene=scene, history=i, side=side, prefix=j, truth=labels[k],
                                 arm=arm, q=q, acquired=rec['acquired'], cost=64,
                                 carry=rec['carry'], state=state[k], contact=int(contact),
                                 residual=rec['cells'], tracks=proof['tracks'] if proof else '',
                                 uncovered=proof['unresolved'] if proof else ''))
        for arm, state in states.items():
            new = (state != states['carry'])
            require(not (new & (states['carry'] != 'UNKNOWN')).any(), 'base changed')
            bad = ((state == 'PASS') & (labels == 'PENETRATION')) | (
                (state == 'REJECT') & (labels != 'PENETRATION'))
            summary[scene][arm] = dict(counts=d.table(labels, state), changed=int(new.sum()),
                                      by_layout=new.reshape(12, -1).sum(1).tolist(),
                                      errors=int(bad.sum()),
                                      contacts=sum(row['contact'] for row in rows
                                                   if row['scene'] == scene and row['arm'] == arm))
    d.save_csv(out/'cases.csv', rows)
    d.dump(out/'summary.json', summary)
    require(all(x['errors'] == 0 for result in summary.values() for a, x in result.items()
                if a != 'stale'), 'unsafe certificate')
    print(json.dumps(summary))


def main(out, folder, fresh):
    start = seg.replay.load(folder, d.B1, 'start', ('initial', 'axes', 'grant', 'cols'))
    fields = ('q', 'sampled', 'columns', 'rows')
    raw = seg.replay.load(folder, d.B1, 'requests', ['live__'+k for k in fields])
    plan = {k: raw['live__'+k] for k in fields}
    source = seg.replay.load(fresh, seg.b.NEW, 'measurement', ('wide', 'axes'))
    require(np.array_equal(start['axes'], source['axes']), 'old axes')
    old = np.take_along_axis(source['wide'], start['cols'][..., None], axis=1)
    jobs = d.contracts(start, plan, old)
    pick = np.stack([job[-1]['near64'] for job in jobs])
    cols = np.take_along_axis(plan['columns'], pick, axis=1)
    require(cols.shape == (189, 64) and (np.diff(np.sort(cols), axis=1) > 0).all(), 'quota')
    seg.d.seal(out/'order.npz', dict(cols=cols, rows=plan['rows']))
    bank = seg.replay.load(folder, d.B1, 'decisions', ('live__depth',))['live__depth']
    bought = np.take_along_axis(bank, pick[None], axis=-1)
    require(bought.shape == (3, 189, 64) and np.isfinite(bought).all()
            and (bought > .05).all(), 'sensor payments')
    records = [[infer(job, c, z) for job, c, z in zip(jobs, cols, frame, strict=True)]
               for frame in bought]
    d.dump(out/'predictions.json', records)
    score(out, folder, start, plan, records)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
