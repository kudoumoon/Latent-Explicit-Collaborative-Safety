"""C7. Same D4 clocks and budget, same angular selector, expanded address pool."""
from pathlib import Path
import json
import sys

import numpy as np

from . import track as c
from .core import require
from wms.spatial import EPS

d, seg = c.d, c.seg


def combine(result, arm):
    if result['carry'] != 'UNKNOWN':
        return result['carry'], False
    proofs = [result['arms'][a] for a in ('speed', arm)]
    choices = {p['state'] for p in proofs} - {'UNKNOWN'}
    require(len(choices) <= 1, 'physical contradiction')
    return next(iter(choices), 'UNKNOWN'), any(p['contact'] for p in proofs)


def focus(pool, anchor):
    require(pool.ndim == 1 and len(np.unique(pool)) == len(pool) >= 64, 'query capacity')
    offset = np.abs(d.THETA[pool]-d.THETA[anchor])
    return pool[np.argsort(offset, kind='stable')[:64]]


def counterexample(sensor, i, side, j, t, q):
    """Scoring only. Keep the entire history through sampling, then accelerate one post."""
    world, _, action = sensor._action(i, 'fixed', side, j)
    gap = np.linalg.norm(world.centers-action, axis=1)-world.radii-c.tc.Body.radius
    p = gap.argmin()
    require(abs(gap[p]) <= EPS, 'not endpoint contact')
    unit = action/np.linalg.norm(action)
    require(np.linalg.norm(world.centers[p]-(world.centers[p]@unit)*unit) < 1e-9,
            'off-axis contact')
    c.scene_check(i, 'fixed', side, j, unit, np.linalg.norm(action))
    shift = .5*.02*(1-t)**2
    end = np.linalg.norm(world.centers[p]-shift*unit-action)-world.radii[p]-c.tc.Body.radius
    # Minimum braking clearance is Lipschitz in the displacement of the obstacle.
    stop_bound = sensor.gap(i, 'fixed', side, j, q)-shift
    require(.02*(1.-t) < c.tc.SPEED and stop_bound >= -EPS, 'brake not certified')
    return dict(t=t, endpoint=float(end), stop_bound=float(stop_bound))


def evaluate(out, folder, start, plan, logs):
    from experiments.E4_67C22_segment import sensor
    truth = seg.replay.load(folder, d.B1, 'scores', ('gap', 'stopped'))
    pending = start['initial'] == 'UNKNOWN'
    rows, report = [], {}
    for f, scene in enumerate(d.SCENES):
        labels = d.labels(truth['gap'][f])
        report[scene] = {}
        for policy, frames in logs.items():
            report[scene][policy] = {}
            for arm in ('carry', 'speed', 'bounded', 'gentle', 'linear'):
                decisions = start['initial'].copy()
                contacts = 0
                gain, loss = [], []
                for r, (i, side, j) in enumerate(plan['rows']):
                    k = i, side, j
                    result = frames[f][r]
                    q = result['decision']
                    base = logs['pool'][f][r]
                    require(q == base['decision'] and q == plan['q'][k], 'mismatched clock')
                    dec, contact = ((result['carry'], False) if arm == 'carry'
                                    else combine(result, arm))
                    prev = base['carry'] if arm == 'carry' else combine(base, arm)[0]
                    require(prev == dec or 'UNKNOWN' in (prev, dec), 'opposing outcomes')
                    if dec != prev:
                        (loss if dec == 'UNKNOWN' else gain).append(int(i))
                    decisions[k] = dec
                    contacts += int(contact)
                    require(not contact or labels[k] == 'CONTACT', 'false contact')
                    stopped = truth['stopped'][f][k][np.searchsorted(seg.TICKS, q)+1]
                    require(stopped >= -EPS, 'braking gap')
                    rows.append(dict(scene=scene, policy=policy, arm=arm, history=i,
                                     side=side, prefix=j, q=q, truth=labels[k], state=dec,
                                     contact=int(contact), carry=result['carry'], pool=prev,
                                     stop_gap=stopped, cost=64))
                report[scene][policy][arm] = dict(counts=d.table(labels, decisions),
                    certificates=contacts, gained=len(gain), lost=len(loss),
                    gain_layouts=len({i//9 for i in gain}), loss_layouts=len({i//9 for i in loss}))
    d.save_csv(out/'cases.csv', rows)
    examples = []
    fixed = d.SCENES.index('fixed')
    for r, (i, side, j) in enumerate(plan['rows']):
        k = i, side, j
        if abs(truth['gap'][fixed][k]) <= EPS:
            example = counterexample(sensor, i, side, j, plan['sampled'][k], plan['q'][k])
            examples.append(dict(row=r, **example))
            if example['endpoint'] < -EPS:
                for frames in logs.values():
                    result = frames[fixed][r]
                    require(all(combine(result, arm)[0] != 'PASS'
                                for arm in ('speed', 'bounded', 'gentle')), 'hidden-change leak')
    require(len(examples) == int((np.abs(truth['gap'][fixed]) <= EPS).sum()), 'missing contacts')
    d.dump(out/'examples.json', examples)
    d.dump(out/'summary.json', report)
    for row in rows:
        require(not (row['state'] == 'PASS' and row['truth'] == 'PENETRATION')
                and not (row['state'] == 'REJECT' and row['truth'] != 'PENETRATION'), 'wrong decision')
    require(len(rows) == 3*2*5*int(pending.sum()), 'incomplete receipts')
    print('sealed', len(rows), 'branches', len(examples), 'contact pairs')


def main(out, folder, fresh, parent):
    from experiments.E4_67C22_segment import sensor
    start = seg.replay.load(folder, d.B1, 'start', ('initial', 'axes', 'grant', 'cols'))
    fields = ('q', 'sampled', 'columns', 'rows')
    raw = seg.replay.load(folder, d.B1, 'requests', ['live__'+k for k in fields])
    plan = {k: raw['live__'+k] for k in fields}
    source = seg.replay.load(fresh, seg.b.NEW, 'measurement', ('wide', 'axes'))
    require(np.array_equal(start['axes'], source['axes']), 'old axes')
    old = np.take_along_axis(source['wide'], start['cols'][..., None], axis=1)
    jobs = d.contracts(start, plan, old)
    require(d.digest(parent/'predictions.json') ==
            'd693e29c535590bce79b3be382710e33132c7be8555e33457059bf82d4cae10e',
            'C6 parent')
    logs = {'pool': json.loads((parent/'predictions.json').read_text())}
    columns = np.stack([focus(np.arange(len(d.THETA)), job[0]['nearest_col']) for job in jobs])
    seg.d.seal(out/'order.npz', dict(cols=columns, rows=plan['rows']))
    # The harness alone dispatches the scenario and returns the prepaid distances.
    readings = np.array([[d.ranges(sensor.observe(int(i), scene, job[0]['acquired'], cols)[:, :2])
                          for job, cols, (i, _, _) in zip(jobs, columns, plan['rows'], strict=True)]
                         for scene in d.SCENES])
    require(readings.shape == (3, 189, 64) and np.isfinite(readings).all()
            and (readings > .05).all(), 'measurement')
    seg.d.seal(out/'readings.npz', dict(depth=readings))
    logs['rig'] = [[c.infer(job, cols, depth)
                    for job, cols, depth in zip(jobs, columns, frame, strict=True)] for frame in readings]
    d.dump(out/'predictions.json', logs['rig'])
    evaluate(out, folder, start, plan, logs)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
