"""Offline upper bounds for convex pairwise fusion. No model, fitting, or pose measurement."""
import numpy as np

from experiments.E4_29_increment.run import check

EPS = 1e-12
BLOCK = 16
CAPACITY = ("frame", "block", "pixel")
CONSTANT = ("native", "outbound", "inbound", "mean")
ARMS = (*CONSTANT, *CAPACITY)


def close(a, b):
    check(abs(a - b) <= EPS, f"closure {a} vs {b}")


def reduce_plane(x, level):
    check(x.ndim == 2, "plane")
    h, w = x.shape
    if level == "frame":
        return x.sum(keepdims=True)
    if level == "block":
        check(h % BLOCK == w % BLOCK == 0, "unaligned frame")
        return x.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).sum(axis=(1, 3))
    check(level == "pixel", "unknown capacity")
    return x


def expand(x, shape):
    return x.repeat(shape[0] // x.shape[0], 0).repeat(shape[1] // x.shape[1], 1)


def dot(a, b):
    return np.einsum("ijk,ijk->ij", a, b)


def fit_pair(x, y, target, mask=None):
    """Sum over RGB and both times. All thresholds apply after normalizing."""
    check(x.shape == y.shape == target.shape and x.shape[2] == 3 and
          x.dtype == y.dtype == target.dtype == np.float64, "pair precision")
    h, w = x.shape[:2]
    count = h*w if mask is None else int(mask.sum())
    check(count > 0 and (mask is None or (mask.shape == (h, w) and mask.dtype == bool)),
          "support")
    n = 6*count
    mid, direction = (x+y)*.5, (x-y)*.5
    residual = target - mid
    dd = dot(direction, direction)
    dr = dot(direction, residual)
    rr = dot(residual, residual)
    if mask is not None:
        for v in (dd, dr, rr):
            v[~mask] = 0.
    losses = {}
    for name, candidate in (("outbound", x), ("inbound", y), ("mean", mid)):
        err = candidate - target
        sq = dot(err, err)
        losses[name] = float(2 * (sq.sum() if mask is None else sq[mask].sum()))
    losses["native"] = (losses["outbound"]+losses["inbound"])/2
    improvement = float(2*dd.sum())
    close((losses["native"] - losses["mean"])/n, improvement/n)
    close(losses["mean"]/n, 2*rr.sum()/n)
    zeros, active, clipped = {}, {}, {}
    best = min(losses.values())
    for level in CAPACITY:
        norm2, proj = reduce_plane(dd, level), reduce_plane(dr, level)
        support = (np.ones(norm2.shape, dtype=bool) if mask is None
                   else reduce_plane(mask, level) > 0)
        ok = norm2 > 0
        alpha = np.zeros_like(norm2)
        np.divide(proj, norm2, where=ok, out=alpha)
        zeros[level] = int((~ok & support).sum())
        active[level] = int(support.sum())
        clipped[level] = int((np.abs(alpha) > 1).sum())
        # At norm2 == 0 all choices give exactly the same supported RGB.
        alpha = np.clip(alpha, -1., 1.)
        val = losses["mean"] + 2*float(np.sum(alpha*(alpha*norm2-2*proj)))
        check(np.isfinite(val) and -EPS <= val/n <= best/n + EPS, "nested loss bound")
        losses[level] = best = val
    return dict(n=n, sse=losses, improvement=improvement, zeros=zeros, active=active,
                clipped=clipped)


def template_interval(x, y, u, n, p, bit, frame_difference):
    """Each attainable extremum is checked using actual endpoint selections."""
    check(x.dtype == y.dtype == u.dtype == np.float64 and x.shape == y.shape == u.shape
          and n > 0 and bit in (0, 1), "template input")
    z = dot(x-y, u)
    signed = 2*float(z.sum())/n
    close(signed, frame_difference)
    sign = 2*bit-1
    low, high = 0., 0.
    policies = dict(native=p, outbound=p+signed, inbound=p-signed, mean=p)
    radius, worst = {}, {}
    for level in CAPACITY:
        v = reduce_plane(z, level)
        h = float(2*np.abs(v).sum()/n)
        check(np.isfinite(h) and h+EPS >= high and low <= 0., "nested support")
        low, high = -h, h
        select_x = expand(v >= 0, z.shape)
        top = np.where(select_x[..., None], x, y)
        bottom = np.where(select_x[..., None], y, x)
        close(2*float(dot(top-bottom, u).sum())/n, h)
        radius[level] = h
        policies[level] = p+sign*h
        worst[level] = p-sign*h
    close(abs(signed), radius["frame"])
    return dict(p=p, radius=radius, signed=signed, policy_p=policies, adverse_p=worst)


def merge(groups, fixed_sse, fixed_n):
    n = fixed_n + sum(g["n"] for g in groups)
    return {k: (fixed_sse+sum(g["sse"][k] for g in groups))/n for k in ARMS}


def bound_video(video, refs, bit, old, frame_difference):
    check(video.dtype == np.float32 and video.shape == (17, 480, 832, 3), "reference format")
    target = refs[bit]
    mask = (refs[0][7:10] != refs[1][7:10]).any(axis=-1)
    check(np.array_equal(mask[0], mask[2]) and np.all(mask.any((1, 2)))
          and old["bit"] == bit and old["pixels"] == int(mask.sum()), "mask")
    rows = []
    for t in range(1, 8):
        x, y = (video[k].astype(float) for k in (t, 16-t))
        r = target[t].astype(float)/255
        row = fit_pair(x, y, r)
        row.update(t=t, mirror=16-t)
        close(row["sse"]["native"]/row["n"],
              (old["per_frame"][t]+old["per_frame"][16-t])*.5)
        rows.append(row)
    local = fit_pair(x, y, r, mask[0])
    u = (refs[1][7].astype(float)-refs[0][7].astype(float))/255
    u[~mask[0]] = 0.
    direction = template_interval(x, y, u, 3*int(mask.sum()), old["p"], bit, frame_difference)
    fixed = video[8].astype(float)-target[8].astype(float)/255
    fixed_end = video[16].astype(float)-target[16].astype(float)/255
    full = merge(rows, float((fixed**2).sum() + (fixed_end**2).sum()), 2*fixed.size)
    area = merge([local], float((fixed[mask[1]]**2).sum()), 3*int(mask[1].sum()))
    close(full["native"], old["future_mse"])
    close(area["native"], old[("mse_off", "mse_on")[bit]])
    return dict(bit=bit, full=full, local=area, **direction), rows, local
