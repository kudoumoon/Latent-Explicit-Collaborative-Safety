"""LECS T2. Read-only warnings and proposed observation addresses, never clearance."""
from dataclasses import dataclass

import numpy as np

CELLS = 30 * 52
FRAMES = (24, 36, 42)
SEEDS = (6801, 6802, 6803)


def _check(condition, name):
    if not condition:
        raise ValueError(name)


def validate_request(request):
    """Pose eligibility precedes canonicalisation. Metres in the terminal camera."""
    shapes = dict(action=(3,), basis=(3, 2), pose=(49, 4, 4), k=(3, 3), z=(49, 30, 52))
    _check(request.keys() == shapes.keys(), 'observation fields')
    for key, shape in shapes.items():
        x = request[key]
        _check(x.shape == shape and x.dtype.kind == 'f' and np.isfinite(x).all(), key)
    _check(np.all(abs(request['pose'][24:] - np.eye(4)) <= 1e-8), 'moving camera')
    k = request['k']
    _check(k[0, 0] > 0 and k[1, 1] > 0 and np.array_equal(k[2], [0, 0, 1])
           and np.linalg.matrix_rank(k) == 3, 'camera')
    plane = request['basis']
    _check(np.allclose(plane.T @ plane, np.eye(2), rtol=0, atol=1e-5), 'motion plane')
    unit = np.linalg.qr(plane)[0]
    action = request['action']
    _check(np.allclose(action, unit @ (unit.T @ action), atol=1.e-8, rtol=0), 'off plane')
    _check(np.allclose(k[:2, 2], [311.5, 179.5]), 'native camera grid')
    _check((request['z'] >= 0).all(), 'depth')


def _peak(x):
    return int(x.argmax()) if x.max() > 0 else None


@dataclass(frozen=True)
class Reading:
    probability: float
    alert: bool
    seed_scores: tuple
    seed_sites: tuple
    hard_site: int | None
    soft_sites: tuple


def summarise(scores, support, mass_vote):
    """C3 risk and C35 suggestions have different reductions over seeds."""
    for x, shape in ((scores, (3,)), (support, (3, CELLS)), (mass_vote, (3, CELLS))):
        _check(x.shape == shape and np.isfinite(x).all() and
               ((x >= 0) & (x <= 1)).all(), 'seed outputs')
    risk = float(scores.mean())
    soft = mass_vote.mean(axis=0)
    order = np.argsort(-soft, kind='stable')[:4]
    return Reading(risk, risk >= .5, tuple(map(float, scores)), tuple(map(_peak, support)),
                   _peak(support.mean(axis=0)), tuple(int(i) for i in order if soft[i] > 0))


def addresses(sites, neighbours, probabilities, depth):
    """MAP of the seed mixture, for inspection. The displacement uses all neighbours."""
    _check(probabilities.shape == (3, 3, len(sites), 225) and
           np.isfinite(probabilities).all() and (probabilities >= 0).all() and
           np.allclose(probabilities.sum(-1), 1., atol=1e-10, rtol=0), 'conditional match')
    out = {}
    for j, site in enumerate(sites):
        _check(0 <= site < CELLS and depth[48].flat[site] > 0, 'invalid centre')
        rows = []
        for k, frame in enumerate(FRAMES):
            p = probabilities[:, k, j].mean(axis=0)
            index = int(p.argmax())
            cell = int(neighbours[site, index])
            _check(0 <= cell < CELLS and depth[frame].flat[cell] > 0, 'invalid historical site')
            rows.append(dict(frame=frame, cell=cell, weight=float(p[index])))
        out[int(site)] = rows
    return out
