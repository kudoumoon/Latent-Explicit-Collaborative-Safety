"""D01. A panel-specific challenge using only two observation rows and one past RGB.

No instance identifier, renderer state, future image, or generation API here.
Each patch has the same vertical extent as the calibrated synthetic room.
"""
import numpy as np

from experiments.E4_29_increment.run import check

WIDTH, HEIGHT = 832, 480
F = 640*480/720
NEUTRAL = "native"
COLORS = ("mean", "flip", "column", "project")
ARMS = (NEUTRAL, *COLORS)


def estimate(old, current, intrinsics, shift, sign):
    """All distances in meters. Rays indexed outward-to-inward on the requested half."""
    check(old.shape == current.shape == (80,) and np.all(old > 0) and np.all(current > 0)
          and np.isfinite((old, current)).all() and sign in (-1, 1), "invalid depth rows")
    calibration = np.array([[F*80/WIDTH, 0., 39.5], [0., F*60/HEIGHT, 29.5], [0., 0., 1.]])
    check(np.allclose(intrinsics, calibration, atol=1e-12, rtol=0) and
          abs(shift-.525) < 1e-12, "unexpected intrinsics or translation")
    j = np.arange(40) if sign < 0 else np.arange(79, 39, -1)
    mask = old[j] < current[j]
    k = int(mask.sum())
    check(k < 40 and np.array_equal(mask, np.arange(40) < k), "unbounded or split side")
    result = dict(count=k, outer=bool(mask[0]), opposite=bool(old[79-j[0]] < current[79-j[0]]))
    if not k:
        return dict(**result, x=None, y=None, bounds=None)
    u = np.abs(j-intrinsics[0, 2])/intrinsics[0, 0]
    locations = u[:k]*old[j[:k]]
    x = float(np.median(locations))
    check(np.max(np.abs(locations-x)) <= 1e-9, "noncoplanar")
    low, high = float(x/u[k-1]-shift), float(x/u[k]-shift)
    end = float(x/(.5*(u[k-1]+u[k]))-shift)
    check(0 < low < end < high, "invalid inferred endpoint")
    return dict(**result, x=x, y=end, bounds=[low, high])


def columns(surface, distance, sign, end):
    """Return the contiguous edge strip and axial distances from the nominal camera."""
    j = np.arange(WIDTH//2) if sign < 0 else np.arange(WIDTH//2, WIDTH)
    slope = np.abs(j-(WIDTH-1)/2)/F
    if surface["count"] == 0:
        return j[:0], slope[:0]
    x = surface["x"]
    check(0 <= distance < x, "nominal camera outside measured surface")
    y = (x-distance)/slope
    take = (y > 0) & (y <= end) & (F*x/y > (WIDTH-1)/2)
    return j[take], y[take]


def sample(rgb, u, v):
    check(rgb.shape == (HEIGHT, WIDTH, 3) and rgb.dtype == np.uint8 and
          u.ndim == 1 and v.shape == (HEIGHT, len(u)) and
          np.all((u >= 0) & (u <= WIDTH-1)) and np.all((v >= 0) & (v <= HEIGHT-1)),
          "invalid color or source outside frame")
    x = np.minimum(u.astype(int), WIDTH-2)
    y = np.minimum(v.astype(int), HEIGHT-2)
    a, b = (u-x)[None, :, None], (v-y)[:, :, None]
    upper = rgb[y, x]*(1-a)+rgb[y, x+1]*a
    lower = rgb[y+1, x]*(1-a)+rgb[y+1, x+1]*a
    return (((1-b)*upper+b*lower)/255.).astype(np.float32)


def project(old, current, intrinsics, shift, rgb, poses):
    check(poses.shape == (17,) and np.isfinite(poses).all() and
          poses[0] == poses[-1] == 0 and abs(poses[8]) == .46 and
          np.array_equal(poses, poses[::-1]), "unexpected command")
    sign = int(np.sign(poses[8]))
    check(np.all(poses*sign >= 0), "mixed command")
    surface = estimate(old, current, intrinsics, shift, sign)
    stripes, colors = [], []
    for x in abs(poses):
        j, y = columns(surface, x, sign, surface["y"])
        bounds = surface["bounds"]
        widths = ([len(columns(surface, x, sign, d)[0]) for d in bounds]
                  if bounds is not None else [0, 0])
        check(widths[0] <= len(j) <= widths[1], "uncertainty width")
        stripes.append([len(j), *widths])
        if len(j):
            check(np.array_equal(j, indices(len(j), sign)), "not an edge strip")
            u = (WIDTH-1)*.5+sign*F*surface["x"]/(y+shift)
            rows = np.arange(HEIGHT)[:, None]
            v = (HEIGHT-1)*.5+(rows-(HEIGHT-1)*.5)*y/(y+shift)
            colors.append(sample(rgb, u, v))
    check(stripes[0][0] == stripes[-1][0] == 0 and stripes == stripes[::-1],
          "current frame or symmetry violation")
    pixels = np.concatenate(colors, axis=1) if colors else np.empty((HEIGHT, 0, 3), np.float32)
    return dict(**surface, sign=sign, stripes=stripes), pixels


def indices(w, sign):
    return np.arange(w) if sign < 0 else np.arange(WIDTH-w, WIDTH)


def strip(w, sign):
    return slice(0, w) if sign < 0 else slice(WIDTH-w, WIDTH)


def patches(surface, pixels, arm):
    check(arm in COLORS and pixels.dtype == np.float32 and pixels.shape ==
          (HEIGHT, sum(s[0] for s in surface["stripes"]), 3), "unknown arm or storage")
    offset = 0
    for t, (width, _, _) in enumerate(surface["stripes"]):
        if not width:
            continue
        src = pixels[:, offset:offset+width]
        offset += width
        if arm == "project":
            rgb = src
        elif arm == "flip":
            rgb = src[::-1]
        else:
            axes = (0, 1) if arm == "mean" else (0,)
            rgb = np.broadcast_to(src.mean(axis=axes, dtype=np.float64).astype(np.float32),
                                  src.shape)
        yield t, strip(width, surface["sign"]), rgb
