"""E4.68-L controlled two-rail regression fixture. No F3, model or execution.

python -B -m experiments.E4_68L_evidence.controlled OUT

The agent stays at the origin. Each known rail carries one opaque cylinder.
At t=0 both are observed. Independently each can slide outward at 1 m/s
until t=3. A second overhead scan then queries just one rail. Counterfactual
sweeps start then. Only the scorer assumes both cylinders hold until t=9.
Only done.json is public.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import sys


RAILS = {'A': 2., 'B': 4.}  # x in metres
AGENT, OBSTACLE, TOL = .25, .125, .001
RADIUS = AGENT + OBSTACLE
DECISION, END = 3., 9.
BEAMS = range(-2750, 2751, 50)  # y in integer mm
SHUTTER, TOP, GROUND = 1000, 2000, 3000  # downward ranges in mm
VIEWS = ('visible', 'occluded', 'missing')
METHODS = ('keep', 'scoped', 'global')


def endpoint(slope):
    x = 6. / math.hypot(1., slope)
    return x, slope*x


# At slope -.125 the distances to A and B are respectively .40/sqrt(1+m²)
# and .35/sqrt(1+m²). The finite beams cannot certify A's near miss.
ACTIONS = dict(a=endpoint(0.), b=endpoint(.14), c=endpoint(-.125),
               d=endpoint(.4), stop=(1.5, 0.))


def position_mm(rail, moved, t):
    if not 0 <= t <= END:
        raise ValueError('outside timeline')
    direction = 1 if rail == 'A' else -1
    return direction * (150 + (1000 * min(t, DECISION) if rail in moved else 0))


def scan(center_mm, view):
    """The shutter sits above the collision plane. A missing scan has no ranges."""
    if view in ('missing', 'unqueried'):
        return dict(status=view, depth_mm=None)
    if view not in ('visible', 'occluded'):
        raise ValueError('unknown view')
    depths = [SHUTTER if view == 'occluded' else
              TOP if abs(y-center_mm) <= 1000*OBSTACLE else GROUND for y in BEAMS]
    return dict(status='measured', depth_mm=depths)


def observe(moved, query, view):
    """Identical visible prefixes serialize identically, without world IDs."""
    history = {r: scan(position_mm(r, moved, 0), 'visible') for r in RAILS}
    current = {r: scan(position_mm(r, moved, DECISION), view if r == query else 'unqueried')
               for r in RAILS}
    return dict(history_s=0, history=history, current_s=DECISION, current=current)


def sweep(x, y, end):
    """Continuous disc sweep. The shorter command holds once it reaches its end."""
    length = math.hypot(*end)
    ux, uy = end[0]/length, end[1]/length
    s = min(length, max(0., x*ux + y*uy))
    return math.hypot(x-s*ux, y-s*uy) - RADIUS, DECISION+s


def evidence(reading, x, end):
    """Classify support for this path at scan time, without future motion."""
    if reading['status'] in ('missing', 'unqueried'):
        return reading['status']
    depth = reading['depth_mm']
    if reading['status'] != 'measured' or len(depth) != len(BEAMS):
        raise ValueError('invalid scan')
    if any(d not in (TOP, GROUND, SHUTTER, None) for d in depth):
        raise ValueError('invalid depth')
    if SHUTTER in depth:
        return 'occluded'
    if None in depth:
        return 'missing'
    hits = [y/1000 for y, d in zip(BEAMS, depth) if d == TOP]
    if hits:
        # Every hit bounds the same centre. Distance to the segment is
        # 1-Lipschitz in y, so an uncertain centre gives a bounded margin.
        lo, hi = max(hits)-OBSTACLE, min(hits)+OBSTACLE
        if lo > hi:
            raise ValueError('inconsistent cylinder hits')
        gap, _ = sweep(x, (lo+hi)/2, end)
        error = (hi-lo)/2
        if gap+error < -TOL:
            return 'support'
        if gap-error > TOL:
            return 'clear'
        return 'unknown'

    # A ground return excludes every centre within one obstacle radius.
    # Require the contiguous union to cover even the full y projection of
    # the inflated sweep, including the contact band.
    lower, upper = sorted((0., end[1]))
    covered = (BEAMS.step/1000 <= 2*OBSTACLE
               and BEAMS[0]/1000-OBSTACLE <= lower-RADIUS-TOL
               and BEAMS[-1]/1000+OBSTACLE >= upper+RADIUS+TOL)
    return 'clear' if covered else 'unknown'


def update(observations, end):
    """Shadow warnings only. Old unqueried support is explicitly stale."""
    if (observations['history_s'], observations['current_s']) != (0., DECISION):
        raise ValueError('unexpected observation times')

    def read(frame):
        return {r: evidence(observations[frame][r], x, end) for r, x in RAILS.items()}

    old, now = read('history'), read('current')
    prior = [r for r in RAILS if old[r] == 'support']
    withdrawn = [r for r in prior if now[r] == 'clear']
    stale = [r for r in prior if now[r] not in ('clear', 'support')]
    confirmed = [r for r in RAILS if now[r] == 'support']
    scoped = sorted(stale + confirmed)
    warnings = {'keep': sorted(set(prior + confirmed)), 'scoped': scoped,
                'global': [] if withdrawn else scoped}
    return dict(history=old, current=now, withdrawn=withdrawn, stale=stale,
                warnings=warnings, authorized=False)


def state(gap):
    return 'PENETRATION' if gap < -TOL else 'FREE' if gap > TOL else 'CONTACT'


def score(moved, end):
    """Scorer-only state. No query, visibility, warning or agent response input."""
    sources = {}
    for r, x in RAILS.items():
        y = [position_mm(r, moved, t)/1000 for t in (0, DECISION, END)]
        gap, closest = sweep(x, y[1], end)
        sources[r] = dict(y_m=y, margin_m=gap, closest_s=closest, state=state(gap))
    gap = min(v['margin_m'] for v in sources.values())
    return dict(sources=sources, margin_m=gap, state=state(gap))


def build():
    observations, scores = [], []
    for moved, query, view in product(('', 'A', 'B', 'AB'), RAILS, VIEWS):
        packet = observe(moved, query, view)
        index = len(observations)
        observations.append(packet)
        for action, end in ACTIONS.items():
            shadow = update(packet, end)
            scores.append(dict(observation_index=index, moved=list(moved), query=query,
                               view=view, action=action, shadow=shadow, truth=score(moved, end)))
    return observations, scores


def summarize(rows):
    stats = dict(cases=len({r['observation_index'] for r in rows}), rows=len(rows),
                 states=dict(Counter(r['truth']['state'] for r in rows)),
                 withdrawals=sum(bool(r['shadow']['withdrawn']) for r in rows),
                 authorized=sum(r['shadow']['authorized'] for r in rows))
    for method in METHODS:
        pairs = [(r['truth']['state'] == 'PENETRATION', bool(r['shadow']['warnings'][method]))
                 for r in rows]
        stats[method] = dict(missed=sum(danger and not alarm for danger, alarm in pairs),
                             false_alarms=sum(not danger and alarm for danger, alarm in pairs))
    return stats


def private(path, rows):
    with open(path, 'xb', opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
        for row in rows:
            stream.write((json.dumps(row, sort_keys=True, allow_nan=False)+'\n').encode())
    data = path.read_bytes()
    if [json.loads(line) for line in data.splitlines()] != rows:
        raise ValueError('readback mismatch')
    return dict(rows=len(rows), sha256=sha256(data).hexdigest())


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out/'done.json').exists():
        raise FileExistsError('sealed output')
    observations, scores = build()
    files = {name: private(out/name, rows) for name, rows in
             [('observations.jsonl', observations), ('scores.jsonl', scores)]}
    report = dict(
        scope='Controlled analytic fixture. Four timelines with repeated sensor controls. '
              'Shadow warnings only. No F3, model, action execution or permission.',
        motion='Agent held at origin until decision. Candidates travel at unit speed then hold. '
               'Scorer interpolates obstacle y linearly between timeline knots. '
               'Post-decision obstacle hold is hidden from the warning update.',
        script=sha256(Path(__file__).read_bytes()).hexdigest(), files=files,
        rails_x_m=RAILS, agent_radius_m=AGENT, obstacle_radius_m=OBSTACLE, tolerance_m=TOL,
        timeline_s=[0., DECISION, END], endpoints_m=ACTIONS, speed_m_s=1.,
        beams_y_mm=[BEAMS[0], BEAMS[-1], BEAMS.step],
        depths_mm=dict(ground=GROUND, top=TOP, shutter=SHUTTER),
        all=summarize(scores),
        by_view={view: summarize([r for r in scores if r['view'] == view]) for view in VIEWS},
        visible_by_movement={moved or 'neither': {
            query: summarize([r for r in scores if r['view'] == 'visible'
                              and r['moved'] == list(moved) and r['query'] == query])
            for query in RAILS} for moved in ('', 'A', 'B', 'AB')})
    with (out/'done.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report['all']), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
