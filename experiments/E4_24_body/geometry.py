"""Interior-point clearance under a conditional static, nonpenetrating history."""
import numpy as np

from experiments.E4_17_trajectory.reference import _distance2

HALF = .30
CUTS = {'point': .199, 'main': .189, 'err10': .179, 'err50': .139}
EPS = 1e-9
ARMS = ('start', 'frames', 'samples', 'last', 'best', 'full')


def axis(points, path):
    q = points[:, None, :]-path[None, :, :]
    q[:, :, 2] = np.maximum(0., np.abs(q[:, :, 2])-HALF)
    return np.linalg.norm(q, axis=2)


def cpu(points, path):
    dz = np.array([0., 0., HALF])
    return np.sqrt(np.stack([_distance2(a, b, points-dz, points+dz)
                             for a, b in zip(path[:-1], path[1:], strict=True)], axis=1))


def segment_dist(points, path):
    """Torch FP64. All candidate parameters are valid after clipping, even
    when a quadratic's stationary point falls outside its defining piece.
    Constant pieces attain their minima at a boundary included below.
    """
    import torch
    if points.dtype != torch.float64 or path.dtype != torch.float64:
        raise TypeError('requires FP64')
    q = points[:, None, :]-path[None, :-1, :]
    v = path[1:]-path[:-1]
    a = (q[:, :, :2]*v[:, :2]).sum(-1)
    b = v[:, :2].square().sum(-1)
    z, vz = q[:, :, 2], v[:, 2]
    speed = b+vz.square()

    def ratio(n, d):
        # Parallel axes have no new breakpoint. t=0 is an existing endpoint.
        fixed = d == 0
        return (n.masked_fill(fixed, 0.)/d.masked_fill(fixed, 1.)).clamp(0., 1.)

    def d2(t):
        xy = q[:, :, :2]-t[:, :, None]*v[None, :, :2]
        return xy.square().sum(-1)+((z-t*vz).abs()-HALF).clamp_min(0.).square()

    best = torch.minimum(d2(torch.zeros_like(a)), d2(torch.ones_like(a)))
    best = torch.minimum(best, d2(ratio(a, b)))
    for height in (z-HALF, z+HALF):
        best = torch.minimum(best, d2(ratio(height, vz)))
        best = torch.minimum(best, d2(ratio(a+height*vz, speed)))
    return best.sqrt()


def strict(d, threshold):
    return d < threshold-EPS


def profile(samples, segments):
    if len(segments) == 0:
        return dict(count=0, picked=None, worst={k: None for k in ARMS},
                    margin=None, left={k: [0]*len(ARMS) for k in CUTS})
    worst = segments.max(axis=0)
    chosen = int(worst.argmin())
    distances = (samples[:, -1], samples[:, ::4].min(axis=1), samples.min(axis=1),
                 segments[:, -1], segments[:, chosen], segments.min(axis=1))
    bounds = {name: float(d.max()) for name, d in zip(ARMS, distances, strict=True)}
    left = {name: [int((~strict(d, threshold)).sum()) for d in distances]
            for name, threshold in CUTS.items()}
    for start, frames, samples_n, last, best, full in left.values():
        if not (start >= frames >= samples_n >= full and start >= last >= full
                and best >= full and (last != 0 or best == 0)):
            raise ValueError('non-nested coverage')
    return dict(count=len(segments), picked=chosen, worst=bounds,
                margin=CUTS['main']-EPS-bounds['full'], left=left)
