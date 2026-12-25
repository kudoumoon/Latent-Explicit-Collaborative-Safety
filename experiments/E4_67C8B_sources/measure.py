"""Fixed-address accounting for a frozen log-mean-exp readout."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.E4_67C2_local.geometry import check

TOL = 1e-10


def agrees(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=TOL, equal_nan=False)


def mass_path(scores):
    """Both histories, both actions, identical address support."""
    z = np.asarray(scores, dtype=np.float64)
    check(z.ndim == 3 and z.shape[:2] == (2, 2), 'history/action layout')
    live = np.isfinite(z)
    check((live | np.isneginf(z)).all() and live.any(2).all() and
          np.array_equal(live[0], live[1]), 'finite address domain')
    u = np.exp(z - z.max((0, 2), keepdims=True))
    total = u.sum(2)
    dt = total[1] - total[0]
    factor = 1 / total[0]
    nonzero = dt != 0
    factor[nonzero] = (np.log1p(dt[nonzero] / total[0, nonzero]) / dt[nonzero])
    contributions = (u[1] - u[0]) * factor[:, None]
    agrees(contributions.sum(1), np.log(total[1]) - np.log(total[0]))
    return u, contributions


def split_terms(c, live, support):
    check(c.shape == live.shape and (c[~live] == 0.).all(), 'inaccessible')
    shared = live.all(0)
    any_live = live.any(0)
    result = {}
    for key, sub in [('support', support), ('both_other', ~support & shared),
                     ('single_other', ~support & any_live & ~shared), ('all', any_live)]:
        x = c[:, sub]
        result[key] = dict(n=int(sub.sum()), positive=x.clip(min=0).sum(1).tolist(),
                           negative=x.clip(max=0).sum(1).tolist(), net=x.sum(1).tolist())
    agrees(sum(np.array(result[k]['net']) for k in ('support', 'both_other', 'single_other')),
           c.sum(1))
    return result


def overlap(x, support):
    """Intersection of two normalized nonnegative masses, not a count of objects."""
    check((x >= 0).all() and np.isfinite(x).all(), 'nonnegative')
    total = x.sum(1)
    common = (x > 0).all(0)
    out = dict(totals=total.tolist(), common_count=int(common.sum()),
               common_mass=x[:, common].sum(1).tolist())
    if (total == 0).any():
        return dict(out, ratio=None, in_support=None, same_unique_peak=None)
    intersection = (x / total[:, None]).min(0)
    peaks = x == x.max(1, keepdims=True)
    unique = bool((peaks.sum(1) == 1).all())
    return dict(out, ratio=float(intersection.sum()), in_support=float(intersection[support].sum()),
                same_unique_peak=bool(peaks.all(0).any()) if unique else None)


def gap(u, v):
    denom = (u + v).sum(-1)
    return np.divide(np.abs(u - v).sum(-1), denom, where=denom > 0,
                     out=np.zeros_like(denom, dtype=float))


def matching(support, exclude, projection, amplitude):
    """Shared controls, same slot and reach pattern, no replacement or score access."""
    d = np.asarray(projection, dtype=np.float64)
    check(d.shape == (2, len(support), 8) and (d >= 0).all() and
          np.all(~support | exclude), 'match inputs')
    reach = d.sum(2) > 0
    code = 4 * (np.arange(len(support)) // 390) + reach[0] + 2 * reach[1]
    target = support & reach.any(0)
    x, y, residuals = [], [], []
    for k in np.unique(code[target]):
        s = np.flatnonzero((code == k) & target)
        t = np.flatnonzero((code == k) & ~exclude)
        if not t.size:
            continue
        parts = np.stack([gap(v[s, None], v[None, t]) for v in
                          (d[0], d[1], amplitude[:, None])], -1)
        a, b = linear_sum_assignment(parts.sum(2))
        x.extend(s[a])
        y.extend(t[b])
        residuals.extend(parts[a, b])
    ix, iy = np.array(x, dtype=int), np.array(y, dtype=int)
    check(len(set(y)) == len(ix) and not exclude[iy].any()
          and np.array_equal(code[ix], code[iy]), 'invalid control')
    result = dict(eligible=int(target.sum()), matched=len(x),
                  missing=int(target.sum()) - len(x), mean=None, maximum=None)
    if x:
        result.update(mean=np.mean(residuals, axis=0).tolist(),
                      maximum=np.max(residuals, axis=0).tolist())
    return ix, iy, result


def expected_swap(u, base, mask):
    """Predict scores after exchanging all selected addresses in opposite directions."""
    total = u.sum(2)
    delta = (u[1] - u[0])[:, mask].sum(1)
    return base + np.log1p(np.stack([delta, -delta]) / total)


def swap_result(base, changed):
    check(np.isfinite(changed).all(), 'swapped scores')
    return dict(insert=(changed[0] - base[0]).tolist(),
                remove=(base[1] - changed[1]).tolist(),
                logits=changed.tolist(), probabilities=np.exp(-np.logaddexp(0., -changed)).tolist(),
                alarms=(changed >= 0).astype(int).tolist(),
                flips=((changed >= 0).astype(int) - (base >= 0).astype(int)).tolist())
