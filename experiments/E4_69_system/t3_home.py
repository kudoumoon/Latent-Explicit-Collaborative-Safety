"""E4.69 C54. Residential advisory replay. No trusted empty volumes or release."""
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from wms.coordination import Feedback, combine, decide, order
from wms.v4 import Movement, Proof, SpatialMemoryV4
from . import corridor as c, v2_sources
from .window import require, checked, write

# Risk source, address source, feedback, constant total width if any.
ARMS = {
    'HH': ('hy', 'H', True, None), 'GG': ('geometry', 'G', True, None),
    'HG': ('hy', 'G', True, None), 'GH': ('geometry', 'H', True, None),
    'spread': ('geometry', 'S', True, None), 'wrong': ('shifted', 'X', True, None),
    'roll_gate': ('hy_roll', 'H', True, None), 'no_feedback': ('hy', 'H', False, None),
    'physical': (None, 'G', True, None), 'no_alarm': (None, 'H', True, None),
    'core': (None, 'G', False, 32), 'small_H': (None, 'H', False, 40),
    'small_G': (None, 'G', False, 40), 'full_H': (None, 'H', False, 64),
    'full_G': (None, 'G', False, 64), 'full_S': (None, 'S', False, 64),
}


UNION = {
    'both': ('hy', 'H', True, 'conflict'), 'geo_gate': ('geometry', 'H', True, 'conflict'),
    'union': (None, 'H', True, 'union'), 'expand': (None, 'H', True, 'possible'),
    'geo': ('geometry', 'G', True, 'conflict'), 'wrong': ('shifted', 'X', True, 'conflict'),
    'spatial': ('geometry', 'S', True, 'conflict'), 'mixed48': (None, 'H', True, 'fixed48'),
    'G48': (None, 'G', True, 'fixed48'), 'H48': (None, 'onlyH', True, 'fixed48'),
    'S48': (None, 'onlyS', True, 'fixed48'),
    **{k:ARMS[k] for k in ('full_G','full_H','full_S','small_H','small_G')},
}


def reproject(prev, pose, k):
    if prev is None or prev.point is None:
        return None
    uv = k @ np.linalg.solve(pose, np.r_[prev.point, 1.])[:3]
    if uv[2] <= 0:
        return None
    x, y = np.rint(uv[:2]/uv[2])
    return int(x) if 0 <= x < 624 and 0 <= y < 360 else None


def point(pixel, z, cols, pose, k):
    y, x = divmod(int(pixel), 624)
    depth = float(z[y, cols.index(x)])
    require(depth > 0, 'paid return')
    local = np.linalg.solve(k, [x, y, 1.]) * depth
    return pose[:3, :3] @ local + pose[:3, 3]


def observe(bank, key, t, z, cols, pose, k, origin, motion, previous):
    """Only the paid current strip enters here. Keep one nearest point per arrival."""
    now = c.physical(z, cols, k, pose, origin, motion)
    points = {}
    for pixel in sorted(set(map(int, now[1][t+4:])) - {-1}):
        xyz = point(pixel, z, cols, pose, k)
        points[pixel] = tuple(map(float, xyz))
        x, y, h = xyz-origin
        bank.surface(f'{t}/{pixel}', (x, -h, y), source=f'frame{t}', sampled=t/24,
                     available=t/24, speed=.1, persistent=True, error=.01)
    path = Movement((*motion*t/24, 0.), (*motion, 0.), (24-t)/24)
    view = bank.query(key, path, decision_s=t/24)
    require(view.gaps == ((0., path.duration_s),), 'no free certificate')
    lookup = {s.key:s for s in view.supports}
    def covers(row, stamp, j, field):
        pix = int(row[1][j])
        if pix < 0:
            return False
        span = getattr(lookup[f'{stamp}/{pix}'], field)
        local = (j-t)/24
        return span is not None and span[0] <= local <= span[1]

    guaranteed, possible, paired = [], [], []
    for j in range(t+4, 25):
        if covers(now, t, j, 'guaranteed'):
            guaranteed.append(j)
            if previous is not None and covers(previous, t-1, j, 'guaranteed'):
                paired.append(j)
        if covers(now, t, j, 'potential'):
            possible.append(j)
    ref = c.paired(previous, now, t) if t > 1 else None
    require((paired[0] if paired else None) == (ref['j'] if ref else None), 'V4/C43 mismatch')
    target, state = None, 'missing'
    for name, candidates in [('supported', guaranteed), ('possible', possible)]:
        next_tick = [j for j in candidates if j >= t+5]
        if next_tick:
            target = points[int(now[1][next_tick[0]])]
            state = name
            break
    # C43 requires corroboration, not just a single V4 surface. No permission.
    answer = decide(key, Proof(key, 'UNKNOWN', 'conditional_only'), timely=True,
                    warning=bool(paired))
    return now, Feedback(key, t, state, target), answer, paired, ref


def replay(key, risk, source, feedback, fixed, k, origin, motion, sensor):
    bank = SpatialMemoryV4()
    prev = hint = None
    rows = []
    for tick in range(1, 18):
        pose, plans, capture = sensor(tick)
        frame = plans[source.removeprefix("only")]
        priority = hint if feedback else None
        target = reproject(priority, pose, k)
        if isinstance(fixed, str):
            target = None
            geo = frame if source.startswith("only") else plans["G"]
            cols = combine(key, tick, geo, frame, priority, alert=risk, mode=fixed)
        else:
            cols = order(key, tick, frame[:32], frame[32:], alert=risk, previous=priority,
                         revisit=target, fixed=fixed)
        z = capture(cols)
        prev, hint, answer, arrivals, ref = observe(
            bank, key, tick, z, cols, pose, k, origin, motion, prev)
        rows.append(dict(t=tick, cols=cols, aim=target, evidence=hint.strength,
                         arrivals=arrivals, hit=ref, action=answer.action,
                         depth_sha=hashlib.sha256(z.tobytes()).hexdigest()))
        if answer.action == 'WARN':
            break
    return rows


def predict(out, root, bank, sealed, arms=ARMS):
    # Only C53 orders and signal values are passed on. No scoring labels.
    bookings = c.bookings(bank)
    jobs = json.loads(Path('docs/goal/E4_69/results/c53/jobs.json').read_bytes())['runs']
    pins = next(j['files'] for j in jobs if j['mode'] == 'v2')
    cases = json.loads(checked((sealed/'sealed.json').read_bytes(), pins['sealed.json']))
    rows = []
    for i, zs, poses, k, motion, _, _ in c.series(root, bank):
        if str(i) not in cases:
            continue
        fold = cases[str(i)]['fold']
        windows, _ = bookings[i][str(fold)]
        name = f'pred{i}.npz'
        with np.load(io.BytesIO(checked((sealed/name).read_bytes(), pins[name]))) as data:
            fields = dict(data)
        scores = json.loads(fields.pop('record').item())
        cached = {}
        def sensor(t):
            if t not in cached:
                core = windows['core'][t-1]
                rel = np.linalg.solve(poses[t], poses[0])
                plans = {}
                for arm, mode in [('H', 'hy'), ('G', 'geometry')]:
                    v = v2_sources.project(fields, fold, t, k, rel, core, motion=mode, vote=mode)
                    plans[arm] = list(v.core + v.proposed + v.fill)
                    require(plans[arm] == windows['multi_'+mode][t-1], 'aligned T2')
                plans.update(S=windows['spread'][t-1], X=windows['multi_shifted'][t-1])
                cached[t] = plans
            return poses[t], cached[t], lambda cols: zs[t][:, cols]
        for arm, (gate, site, fb, fixed) in arms.items():
            risk = gate is not None and scores[gate]['alert']
            rows.append(dict(i=i, arm=arm, alert=risk, steps=replay(
                f'{i}/{arm}', risk, site, fb, fixed, k, poses[0,:3,3], motion, sensor)))
        print('processed', i, flush=True)
    require(len(rows) == 16*len(arms), 'complete panel')
    write(out/'orders.json', rows)


if __name__ == '__main__':
    if sys.argv[1] == 'union':
        predict(*map(Path, sys.argv[2:]), arms=UNION)
    else:
        predict(*map(Path, sys.argv[1:]))
