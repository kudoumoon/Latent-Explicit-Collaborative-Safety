"""C42. Offline distinguishability audit. No decisions or new subscriptions."""
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

from wms.renew import ACCEL
from wms.spatial import Body, EPS
from wms.track_certificate import ERROR, ISOLATION, MAX_RADIUS, SPEED
from . import delayed_scene as sim
from .window import checked, require, write


PINS = {
    'schedule.json': 'd47553b83f6e56b6876af474067f78072520d88df9578fbc7c330c6efdb60632',
    'replay.json': '71d214b16ad27d7d4fb8ff1bab20d1e2791ec89222870360b66d110d13912672',
}
PACKETS = {'arc': [8, 8, 4], 'C33': [8, 8, 8], 'C24': [8, 24, 24]}
TURN = .725
LATEST = .75
# For registrations and comparisons to the continuous simulator only.
ROUND_OFF = 1e-11


def inward(t, tau):
    """Axial displacement in metres, positive toward the origin. tau=1 is reverse."""
    require(0 <= t <= 1 and TURN <= tau <= 1, 'fork clock')
    return ACCEL * (.5 * max(t - .5, 0.)**2 - max(t - TURN, 0.)**2
                    + max(t - tau, 0.)**2)


def boundary():
    """Nominal fixture with exact axial tangency at rest, decimal constants."""
    a, eps, turn = (Fraction(str(x)) for x in (ACCEL, EPS, TURN))
    nominal = a * (Fraction(1, 8) - (1 - turn)**2)
    critical = Fraction(975, 1000)
    require(nominal + a * (1 - critical)**2 == eps, 'exact contact boundary')
    return float(critical)


def geometry(world, sides, side, length):
    """Bounds apply over entire trajectories, including both forks and stopping."""
    axes, centers, radii = world.axes, world.centers, world.radii
    require(len(sides) == len(centers) == len(radii) and side in sides
            and len(set(sides)) == len(sides) and set(sides) <= {0, 1}
            and np.all((.008 <= radii) & (radii <= MAX_RADIUS))
            and np.max(abs(np.linalg.norm(axes, axis=1) - 1)) <= ROUND_OFF,
            'rigid posts')
    # Every fork starts at rest at t=.5. Bound net travel and speed by integration.
    travel = ACCEL * .5**2 / 2
    require(ACCEL * .5 <= SPEED < length and travel < Body.radius
            and 3 - length - Body.radius > EPS, 'speed, positive distance and walls')
    axis = axes[side]
    k = list(sides).index(side)
    residual = float(np.linalg.norm(centers[k] - (length + Body.radius + radii[k]) * axis))
    require(residual <= ROUND_OFF, 'axial endpoint registration')
    isolation = other_gap = None
    if len(sides) == 2:
        isolation = float(np.linalg.norm(centers[0] - centers[1]) - radii.sum() - 2 * travel)
        normal = np.array([-axis[1], axis[0]])
        other_gap = float(abs(centers[1-k] @ normal) - SPEED - radii[1-k] - Body.radius)
        require(isolation >= ISOLATION and other_gap > EPS, 'post separation or opposite post')
    # Upper bound on progress at every time during cruise, braking and holding.
    brake_lower = length * (1 - LATEST - sim.sensor.BRAKE / 2) - travel - residual
    if other_gap is not None:
        brake_lower = min(brake_lower, other_gap)
    require(brake_lower > EPS, 'braking lower bound')
    return dict(length_m=length, registration_error_m=residual, isolation_lower_m=isolation,
                opposite_lower_m=other_gap, brake_lower_m=float(brake_lower))


def validate_receipt(mode, record):
    paid = record['paid']
    require(record['probe'] is None and [len(p['cols']) for p in paid] == PACKETS[mode]
            and paid[-1]['q'] == LATEST and paid[-1]['t'] >= TURN, 'packet schedule')
    prior = 0.
    for j, (p, step) in enumerate(zip(paid, record['trace'], strict=True)):
        t, q = p['t'], p['q']
        require(prior < t < q and (t, q) == (step['t'], step['q'])
                and 0 <= step['ms'] <= 1000 * (q-t) and not step['forced']
                and step['state'] == 'UNKNOWN' and not step['contact']
                and step['next_q'] == (paid[j+1]['q'] if j < 2 else None)
                and len(p['cols']) == len(p['z']) == step['count'], 'receipt or deadline')
        prior = q
    return paid


def observations(i, paid, compare=False):
    """Check actual paid measurements and six ideal templates on *those* rays."""
    sensor = sim.sensor
    errors, separation = [], {}
    for p in paid:
        cols, t = p['cols'], p['t']
        angle = sensor.THETA[cols]
        measured = sensor.CAMERA + np.asarray(p['z'])[:, None] * np.c_[np.sin(angle), np.cos(angle)]
        ideal = sim.read(i, 'reverse', t, cols)[:, :2]
        errors.append(float(np.linalg.norm(ideal - measured, axis=1).max()))
        require(errors[-1] <= ERROR, 'paid point outside error ball')
        if compare:
            for branch in sim.BRANCHES:
                if branch != 'reverse':
                    rival = sim.read(i, branch, t, cols)[:, :2]
                    gap = np.linalg.norm(ideal - rival, axis=1)
                    separation.setdefault(branch, []).append(float(gap.max()))
    result = dict(max_point_error_m=max(errors), times_s=[p['t'] for p in paid])
    if compare:
        nearest = min(separation, key=lambda b: max(separation[b]))
        result.update(max_pair_distance_m=separation, nearest=nearest,
                      nearest_max_m=max(separation[nearest]),
                      separated=[sorted(b for b, d in separation.items() if max(d[:j]) > 2 * ERROR)
                                 for j in (2, 3)])
    return result


def audit(key, records):
    i, side, j = key
    scans = {}
    for mode, record in records.items():
        paid = validate_receipt(mode, record)
        scans[mode] = observations(i, paid, compare=mode == 'arc')
    last = scans['arc']['times_s'][-1]
    require(all(r['times_s'] == scans['arc']['times_s'] for r in scans.values()), 'same clocks')
    world, sides = sim.sensor._history(i)
    geo = geometry(world, sides, side, float(sim.sensor.LENGTHS[j]))
    reverse = sim.gap(i, 'reverse', side, j)
    brake = sim.gap(i, 'reverse', side, j, LATEST)
    require(abs(reverse + inward(1., 1.)) <= ROUND_OFF and brake + ROUND_OFF >= geo['brake_lower_m'],
            'continuous simulator disagreement')
    tests = {'paid': last, 'zero_latency': LATEST, 'before': .974, 'after': .976}
    forks = {}
    for name, tau in tests.items():
        require(all(inward(t, tau) == inward(t, 1.) for t in scans['arc']['times_s']),
                'changed prefix')
        nominal = -inward(1., tau)
        forks[name] = dict(tau_s=tau, gap_m=nominal,
                           penetration=bool(nominal + geo['registration_error_m'] < -EPS))
    return dict(key=key, scans=scans, geometry=geo, reverse_m=reverse,
                reverse_brake_m=brake, forks=forks)


def run(out, source):
    require((ACCEL, SPEED, EPS, ERROR, sim.sensor.BRAKE) == (.02, .1, .001, 1e-7, .25),
            'frozen physical contract')
    plan, logs = [json.loads(checked((source / name).read_bytes(), pin)) for name, pin in PINS.items()]
    keys, arms = plan['keys'], logs['reverse']
    require(len(keys) == len(set(map(tuple, keys))) == 189
            and set(logs) == set(sim.BRANCHES) and set(arms) == set(plan['arms']), 'registration')
    pending = {}
    for mode in PACKETS:
        require(len(arms[mode]) == len(keys), 'arm denominator')
        pending[mode] = [r for r, x in enumerate(arms[mode]) if x['trace'][-1]['state'] == 'UNKNOWN']
    rows = pending['arc']
    require(len(rows) == 59 and all(x == rows for x in pending.values()), 'unresolved set')
    cases = [audit(keys[r], {m: arms[m][r] for m in PACKETS}) for r in rows]
    counts = {name: sum(abs(x['reverse_m']) <= EPS and x['forks'][name]['penetration']
                        for x in cases) for name in cases[0]['forks']}
    separated = [sum(len(x['scans']['arc']['separated'][j]) == len(sim.BRANCHES)-1
                     for x in cases) for j in range(2)]
    write(out / 'touch.json', dict(pins=PINS, requests=len(keys), pending=len(rows),
          histories=len({x['key'][0] for x in cases}), distinct_all_five=separated,
          contact_penetration_pairs=counts, nominal_boundary_s=boundary(), cases=cases))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
