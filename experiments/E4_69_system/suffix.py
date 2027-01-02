"""C46. Single-draw development stress replay on previously used histories."""
from pathlib import Path
import os
import sys
from functools import lru_cache

import numpy as np

from . import bridge, gain, pulse, receipts, shortlist, delayed_scene
from .window import require, write

KNOTS = (.5, .625, .75, .875)


def draw(seed):
    return np.random.Generator(np.random.PCG64(seed)).uniform(-.02, .02, (108, 4))


def displacement(accels, t):
    # Integrate successive velocity increments in local time.
    pos = vel = 0.
    for start, accel in zip(KNOTS, accels, strict=True):
        dt = min(.125, max(0., t-start))
        pos += dt*(vel+.5*dt*accel)
        vel += dt*accel
    return pos


class Replay:
    sensor = delayed_scene.sensor

    def __init__(self, accels):
        require(accels.shape == (108, 4) and np.all(abs(accels) <= .02), 'motion')
        self.accels = accels

    def read(self, i, t, cols):
        require(0 <= t <= 1, 'clock')
        x = displacement(self.accels[i], t)
        return self.sensor.observe(i, 'inward' if x < 0 else 'outward', abs(x)/.1, cols)

    @lru_cache(maxsize=4096)
    def gap(self, i, scene, s, j, q=None):
        require(scene == 'draw' and (q is None or 0 <= q <= .75), 'domain')
        w, sides = self.sensor._history(i)
        step = self.sensor.LENGTHS[j]*w.axes[s]
        knots = sorted({0., *KNOTS, 1.} | (set() if q is None else {q, q+.25}))
        changes = np.diff(np.r_[0., self.accels[i]])
        answer = np.inf
        for left, right in zip(knots, knots[1:]):
            for center, radius, side in zip(w.centers, w.radii, sides, strict=True):
                c, b, a = center.copy(), np.zeros(2), np.zeros(2)
                for u, change in zip(KNOTS, changes, strict=True):
                    if left >= u:
                        v = .5*change*w.axes[side]
                        c += u*u*v
                        b -= 2*u*v
                        a += v
                if q is None or left < q:
                    b -= step
                elif left < q+.25:
                    c += 2*q*q*step
                    b -= (1+4*q)*step
                    a += 2*step
                else:
                    c -= (q+.125)*step
                answer = min(answer, delayed_scene.minimum(c, b, a, left, right)
                             -radius-self.sensor.Body.radius)
        return float(answer)


def schedule(rows):
    policies = {}
    for name, trigger, end in (
        ('C24', None, None), ('C33', None, None), ('arc', None, 'arc'),
        ('near_span', None, 'near_span'), ('all', 'all', 'arc'),
        ('H', 'H', 'arc'), ('E', 'E', 'arc'), ('wrong', 'opposite_H', 'arc'),
        ('H_full', 'H', None)
    ):
        arms = []
        for row in rows:
            probe = row['q'] < .75 and trigger and (trigger == 'all' or row['risk'][trigger] >= .5)
            arms.append(['base' if name == 'C24' else 'combo' if probe else 'recent', end])
        policies[name] = arms
    return policies


def run(out, folder, fresh, source, marker):
    keys, _, rows = gain.bank(source)
    start, plan, jobs, states = bridge.prepare(folder, fresh)
    require(np.array_equal(plan['rows'], keys), 'registration')
    plans = schedule(rows)
    early = [pulse.earlier(job) for job in jobs]
    write(out/'schedule.json', dict(arms=plans, keys=keys.tolist()))
    write(marker, dict(run=str(out)))
    seed = int.from_bytes(os.urandom(16), 'little')
    accels = draw(seed)
    write(out/'draws.json', dict(seed=str(seed), accelerations=accels.tolist()))
    sim = Replay(accels)
    logs = {'draw': {}}
    for mode, arms in plans.items():
        batch = []
        for r, (kind, terminal) in enumerate(arms):
            def observe(t, cols):
                return sim.read(keys[r, 0], t, cols)

            def choose(first, second):
                return shortlist.select(terminal, first, second)
            batch.append(pulse.run(jobs[r], states[r], early[r], kind, observe,
                                   selector=choose if terminal else None))
        logs['draw'][mode] = batch
        print(mode, flush=True)
    bridge.d.dump(out/'replay.json', logs)
    write(out/'timing.json', receipts.summarize(logs))
    write(out/'deadlines.json', shortlist.costs(logs))
    bridge.ext.evaluate(out, start, plan, logs, sim)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
