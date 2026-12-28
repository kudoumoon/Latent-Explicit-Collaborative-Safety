"""C23-C. Fixed-clock D3/E3 transfer to new synthetic post layouts, geometry only."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

from experiments.E4_61_exchange import scene
from experiments.E4_67C11_value.intake import dump, fingerprint
from experiments.E4_67C22_segment import essential, projection, renew, retain, sensor
from experiments.E4_67C22_segment import segment as seg
from wms.safemove import require
from wms.spatial import EPS

ANGLES = (27.125, 29.625, 32.875)
DISTANCES = ((.525, .695), (.600, .755), (.625, .800), (.705, .575))
RADII = ((.010, .014), (.014, .010))
LAYOUTS = tuple(product(ANGLES, DISTANCES, RADII))
SPEEDS = dict(inward=-.1, fixed=0., outward=.1)
BUDGET = dict(none=0, greedy=16, e2=16, e3=16, full=64)


def observe(world, speed, t, cols):
    """Harness only. Row 239, identical rig and occlusion rule to C22."""
    cols = np.asarray(cols)
    require(speed in SPEEDS.values() and t in (0., .375, .625)
            and cols.ndim == 1 and cols.dtype.kind in 'iu' and len(cols) > 0
            and np.all((cols >= 0) & (cols < 832)) and len(np.unique(cols)) == len(cols),
            'invalid acquisition')
    a, b = sensor._PROJECTION[cols].T
    depth = np.minimum(3./abs(a), (3.-np.sign(b)*sensor.CAMERA[1])/abs(b))
    norm = a*a+b*b
    delta = world.centers+speed*t*world.axes-sensor.CAMERA
    for (x, y), radius in zip(delta, world.radii, strict=True):
        dot = a*x+b*y
        disc = dot**2-norm*(x*x+y*y-radius**2)
        hit = (dot-np.sqrt(np.maximum(disc, 0.)))/norm
        depth = np.where((disc >= 0.) & (hit > 0.), np.minimum(hit, depth), depth)
    xyz = np.column_stack((sensor._UNPROJECT[cols]*depth[:, None]+sensor.CAMERA,
                           1.+.5*depth/sensor._FOCAL))
    require(np.all(depth > .05) and np.isfinite(xyz).all() and np.all(xyz[:, 2] < 1.031),
            'invalid depth')
    return xyz


def near(axis, j, xyz):
    """C22 near priority, with no model or historical inputs."""
    along = (xyz[:, :2] @ axis).clip(0., sensor.LENGTHS[j])
    closest = np.linalg.norm(xyz[:, :2]-along[:, None]*axis, axis=1).argmin()
    return [np.arctan2(*(xyz[closest, :2]-sensor.CAMERA))]


def eligible(initial, permission):
    return np.argwhere((initial == 'UNKNOWN') & permission)


def prepare(axes, cols, xyz):
    shape = axes.shape[:2]+(3,)
    initial = np.empty(shape, 'U7')
    grant = np.empty(shape+(len(seg.TICKS),), bool)
    for i, side in np.ndindex(shape[:2]):
        axis = tuple(axes[i, side])
        left = seg.possible(axis, cols, xyz[i])
        for j in range(3):
            initial[i, side, j], _ = seg.verify(axis, j, 0., 0., cols, xyz[i])
            grant[i, side, j] = ~seg.stopping_masks(j)[:, left].any(1)
    rows = eligible(initial, grant[..., list(seg.TICKS).index(.5)])
    n = len(rows)
    packed = (len(renew.grid())+7)//8
    plan = dict(rows=rows, columns=np.empty((n, 64), int), cost=np.empty((n, 2), int),
                q=np.full(n, .5), t=np.full(n, .375), path=np.empty((n, packed), 'u1'),
                halt=np.empty((n, packed), 'u1'), old=grant[tuple(rows.T)][:, -1])
    for r, (i, s, j) in enumerate(rows):
        axis = tuple(axes[i, s])
        left = seg.possible(axis, cols, xyz[i])
        path = renew.carry(j, .5, .375, left, 0.)
        halt = renew.carry(j, .5, .375, left, 0., True)
        plan['path'][r], plan['halt'][r] = np.packbits(path), np.packbits(halt)
        pixels, price, missing = renew.choose(axis, path | halt, near(axis, j, xyz[i]), 64)
        plan['columns'][r], plan['cost'][r] = pixels, (price, missing)
    return dict(initial=initial, grant=grant, axes=axes, cols=cols, xyz=xyz), plan


def masks(plan, r):
    return tuple(np.unpackbits(plan[k][r], count=len(renew.grid())).astype(bool)
                 for k in ('path', 'halt'))


def select(axis, j, cols, xyz, path, halt, old):
    """Freeze all retention choices and stop permissions before the second response."""
    all_cells = np.flatnonzero(path | halt)
    bits = retain.exclusions(axis, cols, xyz, all_cells)
    greedy = retain.greedy(bits, halt[all_cells], path[all_cells])
    if old:
        halt = np.zeros_like(halt)
    future = path & seg.necessary(j, .75, .375)
    cells = np.flatnonzero(halt | future)
    bits = bits[:, (halt | future)[all_cells]]
    h, p = halt[cells], future[cells]
    prefix, brake, joint = essential.agenda(bits, h, p, 16)
    missing = ~bits[prefix].any(0)
    e2 = essential.extend(prefix, retain.greedy(bits, h & missing, p & missing))
    e3, price = e2, -1
    if brake >= 0:
        excluded = np.zeros_like(path)
        excluded[cells] = bits.any(0)
        required, image = projection.obligations(future, seg.necessary(j, .75, .625),
                                                  excluded, projection.connect)
        witness = essential.minimum(bits[:, (required | halt)[cells]])
        price = len(witness)
        require(brake <= price <= joint, 'minimum cover order')
        if price <= 16 < joint:
            e3 = essential.extend(witness, e2)
    choices = dict(none=np.empty(0, int), greedy=greedy[:16], e2=e2[:16],
                   e3=e3[:16], full=np.arange(64))
    grant = {}
    for tag, keep in choices.items():
        require(len(keep) == len(np.unique(keep)) == BUDGET[tag], 'retention quota')
        left = seg.possible(axis, cols[keep], xyz[keep]) if len(keep) else np.ones_like(path)
        grant[tag] = old or (len(keep) > 0 and not (left & halt).any())
        if tag == 'e3' and brake >= 0:
            same = np.array_equal(image, renew.carry(j, .75, .625, path & left, .375))
            require((same and grant[tag]) == (price <= 16), 'projection reconstruction')
    require(grant['e2'] == grant['e3'] and (grant['full'] or not any(grant.values())),
            'retained permit')
    return choices, grant, (brake, joint, price)


def follow(axes, plan, reply):
    n = len(plan['rows'])
    control = dict(columns=np.full((n, 64), -1, int), cost=np.full((n, 2), -1, int),
                   prices=np.full((n, 3), -1, int))
    for tag, k in BUDGET.items():
        control[tag] = np.full((n, k), -1, int)
        control[tag+'_grant'] = np.zeros(n, bool)
    for r in np.flatnonzero(reply['state'] == 'UNKNOWN'):
        i, s, j = plan['rows'][r]
        axis = tuple(axes[i, s])
        path, halt = masks(plan, r)
        cols, xyz = plan['columns'][r], reply['xyz'][r]
        keep, grant, price = select(axis, j, cols, xyz, path, halt, plan['old'][r])
        control['prices'][r] = price
        for tag in BUDGET:
            control[tag][r], control[tag+'_grant'][r] = keep[tag], grant[tag]
        require(grant['full'] == (plan['old'][r] or reply['grant'][r]), 'D3 permission')
        if grant['full']:
            remaining = path & seg.possible(axis, cols, xyz)
            target = renew.carry(j, .75, .625, remaining, .375)
            pixels, size, missing = renew.choose(axis, target, near(axis, j, xyz), 64)
            control['columns'][r], control['cost'][r] = pixels, (size, missing)
    return control


def pattern(axis, j, plan, r, xyz, columns, second):
    """Deduplicate verifier inputs, omitting history IDs, layout IDs and truth."""
    return fingerprint(dict(axis=axis, length=np.array(sensor.LENGTHS[j]), xyz=xyz,
                            second_columns=columns, second=second,
                            **{k: plan[k][r] for k in ('old', 'columns', 'path', 'halt')}))


def replay(start, plan, reply, control, acquire):
    n = len(plan['rows'])
    out = dict(second=np.zeros((n, 64, 3)), pattern=np.full(n, '', 'U64'))
    rows = tuple(plan['rows'].T)
    for tag in BUDGET:
        out[tag] = start['initial'].copy()
        out[tag][rows] = reply['state']
    for r in np.flatnonzero(control['full_grant']):
        i, s, j = plan['rows'][r]
        axis = start['axes'][i, s]
        cols, xyz = plan['columns'][r], reply['xyz'][r]
        pixels = control['columns'][r]
        second = acquire(i, .625, pixels)
        out['second'][r] = second
        out['pattern'][r] = pattern(axis, j, plan, r, xyz, pixels, second)
        for tag in BUDGET:
            if not control[tag+'_grant'][r]:
                continue
            keep = control[tag][r]
            path, _ = masks(plan, r)
            if len(keep):
                path &= seg.possible(tuple(axis), cols[keep], xyz[keep])
            active = renew.carry(j, .75, .625, path, .375)
            out[tag][i, s, j], _ = seg.verify(tuple(axis), j, .75, .625, pixels, second,
                                               np.packbits(active))
    return out


def reference(worlds, speed):
    """After decisions only. Sweep both moving cylinders, including brake and hold."""
    gap = np.empty((len(worlds), 2, 3, 4))
    for i, s, j in np.ndindex(gap.shape[:-1]):
        w = worlds[i]
        v, body = speed*w.axes, sensor.LENGTHS[j]*w.axes[s]
        rel = v-body
        gap[i, s, j, 0] = sensor._linear(w.centers, rel, 1., w.radii)
        gap[i, s, j, 1] = sensor._linear(w.centers, v, 1., w.radii)
        for k, q in enumerate((.5, .75), 2):
            stop = w.centers+(q+.25)*v-(q+.125)*body
            gap[i, s, j, k] = min(sensor._linear(w.centers, rel, q, w.radii),
                                   sensor._braking(w.centers+q*rel, rel, body/.5, w.radii),
                                   sensor._linear(stop, v, .75-q, w.radii))
    require(np.isfinite(gap).all(), 'nonfinite reference')
    return gap


def score(start, plan, reply, control, out, gap):
    idx = tuple(plan['rows'].T)
    initial = start['initial']
    y = np.where(gap[..., 0] < -EPS, 'PENETRATION',
                 np.where(gap[..., 0] > EPS, 'FREE', 'CONTACT'))
    stats = dict(n=y.size, first=len(plan['rows']),
                 unstarted=int((initial == 'UNKNOWN').sum()-len(plan['rows'])),
                 initial=seg.clearance.metrics(y, initial, initial)['table'], policies={})
    scores = dict(gap=gap, truth=y)
    full = control['full_grant']
    pending = reply['state'] == 'UNKNOWN'
    require(np.array_equal(full, out['pattern'] != ''), 'acquisition log')
    extra = full & ~plan['old'] & (out['full'][idx] == 'PASS')
    e3_pass = out['e3'][idx] == 'PASS'
    prices = control['prices']
    exact = (prices[:, 2] >= 0) & (prices[:, 2] <= 16)
    stats.update(full_extra=int(extra.sum()), extra_patterns=len(set(out['pattern'][extra])),
                 projected_exact=int(exact.sum()), newly_exact=int((exact & (prices[:, 1] > 16)).sum()))
    for tag, k in BUDGET.items():
        use = control[tag+'_grant']
        state = out[tag]
        brake = np.ones(initial.shape, int)
        brake[idx] = np.where(use, 3, 2)
        actual = np.where(state == 'PASS', gap[..., 0],
                          np.take_along_axis(gap, brake[..., None], -1)[..., 0])
        scores[tag+'_actual'] = actual
        passed = state[idx] == 'PASS'
        gain, loss = e3_pass & ~passed, passed & ~e3_pass
        require(not ((gain | loss) & ~full).any(), 'nonpaired outcomes')
        row = seg.clearance.metrics(y, initial, state)
        row.update(read=int(y.size*416+64*(len(use)+use.sum())), retained=int(k*pending.sum()),
                   second=int(use.sum()), extended=int((use & ~plan['old']).sum()),
                   extra_pass=int((extra & passed).sum()),
                   extra_pass_patterns=len(set(out['pattern'][extra & passed])),
                   e3_gain=int(gain.sum()), e3_loss=int(loss.sum()),
                   e3_gain_patterns=len(set(out['pattern'][gain])),
                   e3_loss_patterns=len(set(out['pattern'][loss])),
                   brake_half=int((~passed & ~use).sum()), brake_late=int((~passed & use).sum()),
                   execution_penetrations=int((actual < -EPS).sum()), min_gap=float(actual.min()),
                   unsafe_backup=int((gap[..., 2][idx] < -EPS).sum()+
                                     (gap[..., 3][idx][use] < -EPS).sum()))
        stats['policies'][tag] = row
    return scores, stats


def main(out):
    require(np.array_equal(sensor.THETA, seg.b.THETA) and renew.V == .1, 'rig or speed contract')
    worlds = [scene.make(d, radii=r, angle=a) for a, d, r in LAYOUTS]
    seals = {}

    def seal(name, arrays):
        seals[name] = seg.d.seal(out/(name+'.npz'), arrays)

    axes = np.stack([w.axes for w in worlds])
    cols = seg.b.spread(416)
    xyz = np.stack([observe(w, 0., 0., cols) for w in worlds])
    start, plan = prepare(axes, cols, xyz)
    seal('start', start)
    seal('requests', plan)
    results = {}
    for name, speed in SPEEDS.items():
        def acquire(i, t, pixels):
            return observe(worlds[i], speed, t, pixels)
        reply = renew.first(start, plan, acquire)
        seal(name+'_first', reply)
        control = follow(axes, plan, reply)
        seal(name+'_selection', control)
        decisions = replay(start, plan, reply, control, acquire)
        seal(name+'_decisions', decisions)
        results[name] = reply, control, decisions
    summary = {}
    for name, speed in SPEEDS.items():
        scores, summary[name] = score(start, plan, *results[name], reference(worlds, speed))
        seal(name+'_scores', scores)
    seals['summary'] = dump(out/'summary.json', dict(layouts=LAYOUTS, speeds=SPEEDS,
                                                  budgets=BUDGET, branches=summary))
    for branch in summary.values():
        for row in branch['policies'].values():
            require(not any(row[k] for k in ('unsafe', 'normal_reject', 'execution_penetrations',
                                             'unsafe_backup')), 'physical contradiction, inspect scores')
    dump(out/'done.json', seals)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
