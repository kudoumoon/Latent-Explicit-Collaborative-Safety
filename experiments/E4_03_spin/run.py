"""Evaluate the identifiability and classical RGB-D controls before any new HY run."""
from collections import Counter
from hashlib import sha256
import json
from time import perf_counter_ns

import numpy as np
from numpy.polynomial import Polynomial as Poly

from . import scene
from .predict import classify, measure, predict, require


def truth(side, sign, motion):
    """Minimum distance from the sphere center to the moving vertical segment."""
    t = Poly([0., 1.])
    impact = np.sqrt(1.4/4.905)
    dx = .60*side - motion*1.38*(t-.5)
    pieces = [(.5, impact, Poly([.24]), 1.50-4.905*t**2),
              (impact, .5+2/3, .24-.55*sign*(t-impact),
               .10 + .85*9.81*impact*(t-impact)-4.905*(t-impact)**2)]
    minimum = np.inf
    for start, end, y, z in pieces:
        cuts = [start, end]
        for h in [.7, 1.3]:
            cuts.extend(r.real for r in (z-h).roots() if np.isreal(r) and start < r.real < end)
        cuts.sort()
        for a, b in zip(cuts, cuts[1:]):
            mid = z((a+b)/2)
            dz = z-.7 if mid < .7 else z-1.3 if mid > 1.3 else Poly([0.])
            d2 = dx**2 + y**2 + dz**2
            times = [a, b]
            times.extend(r.real for r in d2.deriv().roots() if np.isreal(r) and a < r.real < b)
            minimum = min(minimum, min(d2(np.asarray(times))))
    gap = float(np.sqrt(minimum)-.3)
    # Independent time discretization checks possible missed stationary points.
    grid = np.linspace(.5, .5+2/3, 65537)
    tau = np.maximum(grid-impact, 0.)
    z = 1.5-4.905*grid**2 + 1.85*9.81*impact*tau
    dense = float(np.sqrt((.6*side-1.38*motion*(grid-.5))**2+(.24-sign*.55*tau)**2+
                          np.maximum(abs(z-1)-.3, 0.)**2).min()-.3)
    require(abs(dense-gap) < 1e-5 and classify(dense) == classify(gap), 'continuous check')
    return dict(gap=gap, label=classify(gap), check_gap=dense)


def evaluate(seed, side, sign):
    measured, eyes, rgb_hashes, depth_hashes = [], [], [], []
    latency = 0
    for tick, y in enumerate(scene.room.Y):
        rgb, depth = scene.observation(seed, side, sign, tick)
        require(rgb.dtype == np.uint8 and np.isfinite(depth).all() and (depth > 0).all(), 'inputs')
        rgb_hashes.append(sha256(rgb.tobytes()).hexdigest())
        depth_hashes.append(sha256(depth.tobytes()).hexdigest())
        if tick in (6, 7):
            start = perf_counter_ns()
            measured.append(measure(rgb, depth, y))
            eyes.append(float(y))
            latency += perf_counter_ns() - start
    estimate = predict(*measured, eyes)
    estimate['ns'] += latency
    return dict(seed=seed, side=side, sign=sign, rgb=rgb_hashes, depth=depth_hashes,
                estimate=estimate, truth={str(k): truth(side, sign, k) for k in [-1, 1]})


def main():
    counts = {key: Counter() for key in ['depth', 'rgbd']}
    disagreements = 0
    for seed in range(40301, 40313):
        for side in [-1, 1]:
            a, b = [evaluate(seed, side, sign) for sign in (-1, 1)]
            require(a['depth'] == b['depth'] and a['rgb'][0] == b['rgb'][0] and
                    a['rgb'][-1] == b['rgb'][-1], 'unpaired')
            require(all(a['rgb'][i] != b['rgb'][i] for i in [6, 7]), 'no texture difference')
            for k in ['-1', '1']:
                require(a['estimate']['predictions'][k]['depth'] ==
                        b['estimate']['predictions'][k]['depth'], 'depth disagrees')
                labels = {r['truth'][k]['label'] for r in (a, b)}
                disagreements += int(labels == {'FREE', 'PENETRATION'})
            for row in [a, b]:
                print(json.dumps(row, allow_nan=False), flush=True)
                for k, target in row['truth'].items():
                    for arm in counts:
                        predicted = row['estimate']['predictions'][k][arm]
                        counts[arm][target['label']+'_'+predicted] += 1
    require(all(sum(v.values()) == 96 for v in counts.values()), 'size')
    print(json.dumps(dict(counts=counts, min_binary_errors=disagreements)), flush=True)


if __name__ == '__main__':
    main()
