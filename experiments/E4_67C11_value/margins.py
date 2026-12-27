"""C11-B1 loss reductions for one history in an aligned triad."""

import numpy as np


def _finite(name, values):
    if np.ma.is_masked(values) or np.iscomplexobj(values):
        raise ValueError(f'{name} must contain complete real values')
    x = np.asarray(values, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f'non-finite {name}')
    return x


def marginal(y, probabilities, alternatives, lengths):
    """Return baseline minus replacement Brier and interaction losses.

    Row zero is the only history changed. The caller supplies fixed out-of-fold
    probabilities for every slot, with eligibility encoded by y (-1 excluded,
    0 free, 1 blocked). All rectangles involving row zero receive equal weight,
    including those with no target change. Lengths are in metres.
    """
    y = _finite('labels', y)
    p = _finite('probabilities', probabilities)
    q = _finite('alternatives', alternatives)
    lengths = _finite('lengths', lengths)
    if y.shape != (3, 34) or p.shape != y.shape or lengths.shape != (34,):
        raise ValueError('expected a triad with 34 aligned actions')
    if q.ndim != 2 or q.shape[1] != 34 or len(q) == 0:
        raise ValueError('expected at least one replacement with 34 actions')
    if not np.isin(y, (-1., 0., 1.)).all() or np.any(lengths < 0):
        raise ValueError('invalid labels or negative lengths')
    if any(x.min() < 0 or x.max() > 1 for x in (p, q)):
        raise ValueError('probability outside [0, 1]')

    valid = y >= 0
    if not valid[0].any():
        raise ValueError('no eligible Brier actions')
    err = p - y
    same = np.isclose(lengths[:, None], lengths, atol=1e-9, rtol=1e-9)
    if not np.array_equal(same, same.T):
        raise ValueError('asymmetric length comparison')
    np.fill_diagonal(same, False)

    # For each peer j, d = err[0] - err[j]. The graph Laplacian L gives
    # d.T @ L @ d = sum_{a<b} (d[a] - d[b])**2 over eligible edges.
    # A replacement subtracts the same shift h from both d vectors, so the
    # reduction is h.T @ (2 L d - L h). Pool before dividing by the edge count.
    total = np.zeros((34, 34))
    gradient = np.zeros(34)
    count = 0
    for j in (1, 2):
        common = valid[0] & valid[j]
        edges = same & common[:, None] & common
        degree = edges.sum(axis=1)
        laplacian = np.diag(degree) - edges
        total += laplacian
        gradient += laplacian @ (err[0] - err[j])
        count += int(degree.sum()) // 2
    if not count:
        raise ValueError('no eligible same-length rectangles')

    h = p[0] - q
    h[:, ~valid[0]] = 0.
    brier = np.einsum('ij,ij->i', h, 2 * err[0] - h) / valid[0].sum()
    interaction = np.einsum('ij,ij->i', h, 2 * gradient - h @ total) / (4 * count)
    return brier, interaction
