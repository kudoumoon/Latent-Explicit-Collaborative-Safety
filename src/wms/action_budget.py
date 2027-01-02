"""C64 scheduling only. No inferred risk authorizes or vetoes motion."""
import numpy as np


def prioritize(core, risk, weights, repeat=None):
    """Fill exactly eight extra columns, protecting one physical revisit."""
    if (len(core) not in (0, 32) or len(set(core)) != len(core)
            or not 0 <= risk <= 1 or weights.shape != (624,)
            or not np.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError("invalid budget")
    cols = list(core)
    if any(type(x) is not int or not 0 <= x < 624
           for x in cols + ([] if repeat is None else [repeat])):
        raise ValueError("unregistered column")
    booked = repeat is not None and repeat not in cols
    if booked:
        cols.append(repeat)
    quota = int(8*risk+.5)
    grid = np.arange(624)
    distance = np.full(624, 625)
    for c in cols:
        distance = np.minimum(distance, abs(grid-c))
    ranks = weights.copy()
    ranks[cols] = 0
    directed = []
    while len(cols) < len(core)+8:
        if len(directed) < quota and ranks.max() > 0:
            top = np.flatnonzero(ranks == ranks.max())
            c = int(top[np.argmax(distance[top])])
            directed.append(c)
        else:
            c = int(distance.argmax())
        cols.append(c)
        ranks[c] = 0
        distance = np.minimum(distance, abs(grid-c))
    return cols, directed, quota, booked


def priority(risk, passed):
    """Rank six candidates without access to the measurement store."""
    if (risk.shape != (2, 3) or passed.shape != risk.shape or passed.dtype.kind != 'b'
            or not np.isfinite(risk).all()):
        raise ValueError('invalid candidate scores')
    choices = [(s,j) for s in range(2) for j in range(3) if passed[s,j]]
    if not choices:
        return None
    return max(choices, key=lambda a: (risk[a], a[1], -a[0]))


def probe(fetch, split, parity, *, half_only=False):
    """Read a physical block in one call or stop at the first positive half."""
    if parity not in (0, 1) or (split and half_only):
        raise ValueError('unknown partition')
    batches = [(parity,)] if half_only else (
        [(parity,), (1-parity,)] if split else [(0,1)])
    paid = []
    for batch in batches:
        count = fetch(batch)
        if type(count) is not int or not 0 <= count <= 32*len(batch):
            raise ValueError("unverified count")
        paid.append((batch, count))
        if count:
            break
    return paid
