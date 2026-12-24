"""Common coordinates for ray queries and independent raw-depth verification."""
import numpy as np


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def bank_check(moves):
    check(moves.shape == (34, 2) and np.isfinite(moves).all(), 'moves')
    check(np.array_equal(np.where(np.linalg.norm(moves, axis=1) == 0)[0], [1]), 'stop')
    a, b = moves[6:20], moves[20:34]
    axis = moves[0]/np.linalg.norm(moves[0])
    mirror = 2*(a @ axis)[:, None]*axis-a
    check(np.allclose(mirror, b, atol=1e-6) and (a @ [axis[1], -axis[0]] > 0).all()
          and np.allclose(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1), atol=1e-6),
          'mirror')


def ray(k, x, y):
    return np.stack(((x-k[0, 2])/k[0, 0], (y-k[1, 2])/k[1, 1], np.ones_like(x)), -1)


def sweep(points, moves):
    """Sparse point indices. Bounding ball around vertical axis excludes impossible hits."""
    x, y, z = points.T
    dz = np.maximum(abs(z)-.30, 0)**2
    start = x*x+y*y+dz
    ids = np.flatnonzero((start > .205**2) &
                         (start < (np.linalg.norm(moves, axis=1).max()+.20)**2))
    x, y, dz = x[ids], y[ids], dz[ids]
    for i, (a, b) in enumerate(moves):
        if i == 1:
            yield ids[:0]
            continue
        t = np.clip((a*x+b*y)/(a*a+b*b), 0, 1)
        yield ids[(x-a*t)**2+(y-b*t)**2+dz < .195**2]


def addresses(k, poses, moves):
    bank_check(moves)
    y, x = np.indices((15, 26)).reshape(2, -1)
    dx, dy = np.array([[7.5, 23.5, 7.5, 23.5], [7.5, 7.5, 23.5, 23.5]])
    r = ray(k, 32*x[:, None]+dx, 32*y[:, None]+dy)
    depth = (np.arange(80)+.5)*.05
    result, cams = [], []
    for j, t in enumerate(poses):
        rays = r @ t[:3, :3].T
        p = rays[:, :, None, :]*depth[:, None]+t[:3, 3]
        idx = list(sweep(p.reshape(-1, 3), moves))
        result.append(np.stack([np.bincount(i//320*80+i%80, minlength=390*80)
                                for i in idx], axis=0).reshape(34, 390, 80).astype('uint8'))
        cams.append(np.column_stack((rays.mean(1), np.tile(np.r_[t[:3].ravel(), (j+1)/11],
                                                            (390, 1)))))
    return np.concatenate(result, axis=1), np.vstack(cams)


def observe(k, poses, moves, rgb, depth):
    y, x = np.indices((480, 832))
    r = ray(k, x, y)
    tile = (y//32*26+x//32).ravel()
    hist, counts, unique = [], [], []
    for d, t in zip(depth, poses, strict=True):
        j = np.floor(np.minimum(d.ravel(), 4.)*20).astype(int)
        j[d.ravel() == 0] = 81
        hist.append(np.bincount(tile*82+j, minlength=390*82).reshape(390, 82))
        xyz = (r*d[:, :, None]).reshape(-1, 3) @ t[:3, :3].T + t[:3, 3]
        xyz[d.ravel() == 0] = 0
        hits = list(sweep(xyz, moves))
        bins = lambda i: np.bincount(tile[i], minlength=390)
        counts.append(np.stack([bins(i) for i in hits]))
        unique.append(np.stack([bins(np.setdiff1d(hits[a], hits[a+14 if a < 20 else a-14],
                                                  assume_unique=True)) for a in range(6, 34)]))
    colors = rgb.reshape(-1, 15, 32, 26, 32, 3).mean((2, 4)).reshape(-1, 3)
    return dict(hist=np.vstack(hist)/1024, count=np.hstack(counts),
                unique=np.hstack(unique)), colors
