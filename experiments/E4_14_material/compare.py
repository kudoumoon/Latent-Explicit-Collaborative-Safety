"""Frozen two-way association. No world key, exchange bit or outcome inputs."""
from time import perf_counter_ns as clock

import numpy as np

from experiments.E4_02_history.analyze import check
from experiments.E4_05_witness.probe import state
from .material import SIDES


def descriptors(patches):
    check(patches.shape == (13, 2, 32, 36) and np.isfinite(patches).all(), 'patches')
    # The measured plane moves rigidly within each window. Combine in metric space.
    x = patches.mean(0)
    z = x-x.mean((1, 2), keepdims=True)
    st = z.std((1, 2), keepdims=True)
    check((st > 0).all(), 'constant texture')
    z = z/st
    gy, gx = np.gradient(z, .46/31, .50/35, axis=(1, 2))
    theta = np.arctan2(gy, gx) % np.pi
    hist = np.stack([np.histogram(a, bins=16, range=(0., np.pi), weights=w)[0]
                     for a, w in zip(theta, np.hypot(gx, gy))])
    census = np.zeros((2, 30, 34), dtype=np.uint8)
    for i, j in ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)):
        census = census*2+(z[:, i:i+30, j:j+34] >= z[:, 1:-1, 1:-1])
    lbp = np.stack([np.bincount(a.ravel(), minlength=256) for a in census])
    # Both fabric bands have even power. Use axial orientations and metric pitch.
    taper = np.outer(np.hanning(32), np.hanning(36))
    power = abs(np.fft.fft2(z*taper, axes=(-2, -1)))**2
    fy = np.fft.fftfreq(32, d=.46/31)[:, None]
    fx = np.fft.fftfreq(36, d=.50/35)[None, :]
    angle = np.arctan2(fy, fx) % np.pi
    radial = np.hypot(fy, fx)
    def bins(n, m):
        return np.sqrt(np.stack([np.histogram2d(
            radial.ravel(), angle.ravel(), bins=[n, m], range=[[0., 50.], [0., np.pi]],
            weights=p.ravel())[0].ravel() for p in power]))
    # Normalized short-lag autocovariances, across and along the fabric.
    ac = []
    for i in range(6):
        for j in range(-5 if i else 1, 6):
            left = z[:, :32-i, max(0, -j):36-max(0, j)]
            right = z[:, i:, max(0, j):36-max(0, -j)]
            ac.append((left*right).mean((1, 2)))
    return dict(rgb=z.reshape(2, -1), hog=hist, lbp=np.sqrt(lbp),
                coarse=bins(6, 8), spectral=bins(12, 16), covariance=np.stack(ac, 1))


def margin(early, late):
    """Positive favours stay. A degenerate distance or norm gives no vote."""
    check(early.shape == late.shape and early.ndim == 2 and len(early) == 2, 'shape')
    pair = np.stack([early, late]).astype(float)
    check(np.isfinite(pair).all(), 'nonfinite descriptor')
    norms = np.linalg.norm(pair, axis=2, keepdims=True)
    if np.any(norms == 0.):
        return None
    x, y = pair/norms
    a, b = [float(((v-y)**2).sum()) for v in (x, x[::-1])]
    return (b-a)/(a+b) if a+b > 0 else None


def mean(*args):
    if any(v is None for v in args):
        return None
    return float(np.mean(args))


def compare(a, b, mirrored, gpu=None):
    start = clock()
    scores = {k: margin(a[k], b[k]) for k in a}
    scores['explicit'] = mean(*(scores[k] for k in ('hog', 'lbp', 'coarse', 'spectral', 'covariance')))
    scores.update(stay=1., swap=-1., no_history=None)
    if gpu is not None:
        e, l, eg, lg = gpu
        for k in ('vit', 'vae', 'b27', 'b33'):
            scores[k+'_raw'] = margin(e[k], l[k])
            scores[k] = margin(e[k]-eg[k], l[k]-lg[k])
        shared = (scores['explicit'], scores['vit'], scores['vae'])
        scores['cheap'] = mean(*shared)
        scores['joint'] = mean(*shared, scores['b27'])
        scores['joint33'] = mean(*shared, scores['b33'])
        scores['wrong_history'] = mean(*shared, margin((e['b27']-eg['b27'])[::-1], l['b27']-lg['b27']))
    # Blind audit reports raw votes as well. Exact reflection is an observed
    # symmetry in this fixture, not a general occlusion detector.
    choices = {k: ([0, 1] if mirrored or s is None or abs(s) <= 1e-9 else [int(s < 0)])
               for k, s in scores.items()}
    return dict(scores=scores, choices=choices, mirrored=mirrored, match_ns=clock()-start)


def classify(path, lengths, wall):
    x, y, z = path[1]
    check(np.array_equal(path[0], [0., 0., 1.]) and z == 1., 'route')
    if y == 0.:
        check(len(path) == 2 and 0 < x <= 3.7 and wall > 0, 'center corridor')
        # Lane bounds guarantee positive lateral separation from either cart.
        # Only the room wall can bind. This is not a clearance estimate.
        return [state(wall-x-.20)]*2
    check(len(path) == 3 and np.array_equal(path[2], path[0]) and x == 0. and abs(y) == .75, 'lateral')
    i = int(y < 0.)
    return ['UNKNOWN' if lengths[SIDES[i ^ j]] is None else state(1.30-lengths[SIDES[i ^ j]]-.20)
            for j in (0, 1)]


def predict(remaining, choices):
    out = {}
    for k, options in choices.items():
        votes = {remaining[i] for i in options}
        out[k] = votes.pop() if len(votes) == 1 else 'UNKNOWN'
    return out
