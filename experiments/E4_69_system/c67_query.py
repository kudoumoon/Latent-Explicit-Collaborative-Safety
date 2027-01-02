"""C67 research-only readout. No control, memory or measurement changes."""
import numpy as np

TIMES = (24, 12, 6)


def check(ok):
    if not ok:
        raise ValueError('invalid question or correspondence')


def query(xyz, motion):
    check(xyz.shape == (1560, 3) and np.isfinite(xyz).all()
          and motion.shape == (2,) and np.isfinite(motion).all())
    ts = np.arange(4, 25)
    v = xyz[None, :, :2]-ts[:, None, None]*motion/24
    sq = (v*v).sum(-1)+np.maximum(0., abs(xyz[:, 2])-.30)**2
    n, anchor = map(int, np.unravel_index(sq.argmin(), sq.shape))
    close = np.sum((xyz-xyz[anchor])**2, axis=-1) <= .2**2
    todo = [anchor]
    seen = set(todo)
    while todo:
        idx = todo.pop()
        for other in (idx-1, idx+1, idx-52, idx+52):
            if 0 <= other < len(close) and (abs(idx-other)==52 or idx//52==other//52):
                if close[other] and other not in seen:
                    todo.append(other)
                    seen.add(other)
    return dict(anchor=anchor, tick=int(ts[n]), sites=sorted(seen),
                nearest=np.argsort(sq.min(0), kind='stable')[:4].tolist())


def span(t):
    check(4 <= t <= 24)
    return min(range(3), key=lambda k: (abs(t-TIMES[k]), TIMES[k]))


def answer(xyz, motion, offsets, matches, addresses, sites, ticks):
    """Scope both current sources and time before integrating over old neighbours."""
    ids = np.asarray(sites, dtype=int)
    check(len(ids) and np.all(np.diff(ids)>0) and ids.min()>=0 and ids.max()<1560)
    check(len(ticks) and tuple(ticks)==tuple(sorted(set(ticks))))
    n = len(ids)
    # First row is the mean conditional distribution, followed by individual seeds.
    peaks = np.full((4, n), -1.)
    when = np.zeros((4, n), dtype=int)
    best = np.full(n, -1.)
    old = np.zeros((n, 3), dtype=int)
    for tick in ticks:
        k = span(tick)
        q = matches[:, k, ids]
        check(q.shape == (3, n, 225) and (q>=0).all()
              and np.allclose(q.sum(-1), 1, atol=1e-9, rtol=0))
        # offsets are measured old minus current, in the local horizontal frame.
        x, y, z = np.moveaxis(xyz[ids, None]-offsets[k, ids]*(tick/TIMES[k]), -1, 0)
        u, v = motion*tick/24
        sq = (x-u)**2+(y-v)**2+np.maximum(abs(z)-.30, 0)**2
        collision = (q*(sq < .199**2)).sum(-1)
        scores = np.concatenate([collision.mean(0, keepdims=True), collision])
        when[scores>peaks] = tick
        peaks = np.maximum(peaks, scores)
        mass = q.mean(0)/(1+sq/.2**2)
        value = mass.sum(-1)
        change = value>best
        target = addresses[ids, mass.argmax(-1)]
        check((target>=0).all())
        old[change] = np.stack((np.full(n, tick), np.full(n, 48-TIMES[k]), target), 1)[change]
        best = np.maximum(value, best)
    top = np.argsort(-best, kind='stable')[:4]
    j = int(peaks[0].argmax())
    return dict(score=float(peaks[0, j]), seed=peaks[1:].max(1).tolist(),
                peak=[int(ids[j]), int(when[0, j])], sites=ids[top].tolist(),
                history=old[top].tolist(), location=best[top].tolist())
