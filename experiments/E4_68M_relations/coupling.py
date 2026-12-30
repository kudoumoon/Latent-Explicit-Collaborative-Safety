"""M14a. Exact permutation bounds for a single action and centre at a time.

Each graph may choose its own coupling. This relaxation does not imply that
one shared history can achieve the extrema across actions or centres.
"""

import numpy as np


_BATCH = 4096  # At most 4 MiB of uint16 neighborhood masks at k=9.
_POPCOUNT = np.array([mask.bit_count() for mask in range(1 << 9)], dtype=np.int8)


def _deficiency(rows):
    """Hall deficiency max_S (|S| - |N(S)|), including the empty row set."""
    n, k = rows.shape
    neighbors = np.empty((1 << k, n), dtype=np.uint16)
    neighbors[0] = 0
    for i, row in enumerate(rows.T):
        # Append all subsets containing row i to those using only earlier rows.
        size = 1 << i
        np.bitwise_or(neighbors[:size], row, out=neighbors[size:2 * size])
    return (_POPCOUNT[:1 << k, None] - _POPCOUNT[neighbors]).max(axis=0)


def bounds(bits):
    """Return min and max hit counts over bijections as two int64 vectors.

    bits[g, i, j] indicates a hit when row i is coupled to column j in
    graph g. Any maximum matching of hits can be extended to a permutation,
    with only misses on the remaining pairs. Its size is k minus the Hall
    deficiency. The same argument on misses gives the minimum hit count.
    """
    bits = np.asarray(bits)
    if bits.dtype != np.bool_:
        raise TypeError('expected boolean hit indicators')
    if bits.ndim != 3 or bits.shape[1] != bits.shape[2] or not 1 <= bits.shape[1] <= 9:
        raise ValueError('expected shape (n, k, k) with 1 <= k <= 9')
    n, k, _ = bits.shape
    # If all rows or all columns are identical, every permutation has the
    # diagonal's hit count. Avoid subset enumeration for these graphs.
    lower = np.trace(bits, axis1=1, axis2=2, dtype=np.int64)
    upper = lower.copy()
    weights = 1 << np.arange(k, dtype=np.uint16)
    full = (1 << k) - 1
    for start in range(0, n, _BATCH):
        rows = bits[start:start + _BATCH] @ weights
        varying_rows = (rows != rows[:, :1]).any(axis=1)
        varying_columns = ((rows != 0) & (rows != full)).any(axis=1)
        take = np.flatnonzero(varying_rows & varying_columns)
        if take.size:
            selected = rows[take]
            lower[start + take] = _deficiency(selected ^ full)
            upper[start + take] = k - _deficiency(selected)
    return lower, upper
