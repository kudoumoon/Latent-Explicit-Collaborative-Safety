"""E4.36 D02. The measurement interface has no access to scene or trial labels."""
from math import ceil, floor
from time import perf_counter

import cv2
import numpy as np


WIDTH, HEIGHT = 416, 240
F = 640 * 240 / 720
FB = 48.
LANES = (-.48, -.24, -.12, 0., .12, .24, .48)
METHODS = ('left', 'both')
NONE, MANY = 0, 255


def match(center, neighbor, direction):
    """0 for no support, 255 for multiple integer disparities, else q."""
    if (direction not in (-1, 1) or center.shape != neighbor.shape or
            center.dtype != np.uint8 or neighbor.dtype != np.uint8 or
            center.ndim != 3 or center.shape[-1] != 3):
        raise ValueError('invalid rectified RGB pair')
    h, w = center.shape[:2]
    disparity = np.zeros((h, w), np.uint8)
    count = np.zeros_like(disparity)
    for q in range(8, min(w, 101)):
        central, lateral = (slice(None, -q), slice(q, None))
        if direction < 0:
            central, lateral = lateral, central
        difference = cv2.absdiff(center[:, central], neighbor[:, lateral])
        hit = cv2.inRange(difference, (0, 0, 0), (10, 10, 10))
        total = cv2.boxFilter(hit, cv2.CV_16U, (3, 3), normalize=False,
                              borderType=cv2.BORDER_CONSTANT)
        supported = (hit != 0) & (total >= 5 * 255)
        count[:, central] += supported
        np.copyto(disparity[:, central], q, where=supported)
    disparity[count > 1] = MANY
    return disparity


def combine(left, right):
    """A disparity supported in both directions counts once."""
    joint = np.maximum(left, right)
    joint[(left > 0) & (right > 0) & (left != right)] = MANY
    return joint


def stereo(frames):
    if len(frames) != 3 or any(x.shape != (HEIGHT, WIDTH, 3) for x in frames):
        raise ValueError('need three calibrated views')
    left, center, right = frames
    start = perf_counter()
    first = match(center, left, 1)
    middle = perf_counter()
    both = combine(first, match(center, right, -1))
    end = perf_counter()
    return {'left': first, 'both': both}, {
        'left_s': middle - start, 'right_and_union_s': end - middle,
        'left_rgb_bytes': 2 * center.nbytes, 'both_rgb_bytes': 3 * center.nbytes,
    }


def footprint(s, b):
    """Bounds in image-edge coordinates and a clipped half-open pixel box."""
    u = [208 + F * (x - b) / y for x in (s - .217, s + .217) for y in (1.68, 2.)]
    v = [120 + F * (1 - z) / y for z in (.483, 1.517) for y in (1.68, 2.)]
    bounds = [min(u), max(u), min(v), max(v)]
    inside = 0 <= min(u) and max(u) <= WIDTH and 0 <= min(v) and max(v) <= HEIGHT

    def clipped(start, stop, extent):
        return [min(extent, max(0, i)) for i in (ceil(start - .5), floor(stop - .5) + 1)]

    box = clipped(min(v), max(v), HEIGHT) + clipped(min(u), max(u), WIDTH)
    return bounds, inside, box


def endpoints(qmap, b):
    # Include only points with *both* ends on the longitudinal segment.
    rows, cols = np.nonzero((qmap > 0) & (qmap < MANY))
    q = qmap[rows, cols].astype(float)
    near, far = FB / (q + .5), FB / (q - .5)
    keep = (near >= 1) & (far <= 2.7)
    rows, cols = rows[keep], cols[keep]
    dx = (cols + .5 - 208) / F
    dz = (120 - rows - .5) / F
    points = []
    for y in (near[keep], far[keep]):
        x, z = b + y * dx, 1 + y * dz
        points.append((x, y, z, np.maximum(np.abs(z - 1.) - .3, 0.) ** 2))
    return rows, cols, points


def penetration(s, qmap, prepared):
    rows, cols, points = prepared
    if not len(rows):
        return None
    squared = np.maximum(*((x - s) ** 2 + dz2 for x, _, _, dz2 in points))
    idx = int(squared.argmin())  # nonzero() and boolean indexing retain row-major order.
    if squared[idx] >= .199 ** 2:
        return None
    i, j = int(rows[idx]), int(cols[idx])
    return dict(i=i, j=j, q=int(qmap[i, j]), worst_distance=float(np.sqrt(squared[idx])),
                ends=[[float(v[idx]) for v in point[:3]] for point in points])


def probe(s, b, qmap, prepared):
    witness = penetration(s, qmap, prepared)
    bounds, inside, box = footprint(s, b)
    i0, i1, j0, j1 = box
    area = qmap[i0:i1, j0:j1]
    unique = area[(area != NONE) & (area != MANY)].astype(float)
    lower = FB / (unique + .5)
    missing = int(np.count_nonzero(area == NONE))
    ambiguous = int(np.count_nonzero(area == MANY))
    foreground = int(np.count_nonzero(lower < 1.))
    boundary = int(np.count_nonzero((lower >= 1.) & (lower <= 2.901)))
    free = inside and area.size > 0 and len(unique) == area.size and bool((lower > 2.901).all())
    label = 'U'
    reasons = []
    if witness and free:
        reasons.append('contradiction')
    elif witness:
        label = 'P'
    elif free:
        label = 'F'
    else:
        reasons = [k for k, flag in [('outside', not inside), ('missing', missing),
                                     ('ambiguous', ambiguous), ('foreground', foreground),
                                     ('boundary', boundary)] if flag]
        if not reasons:
            raise ValueError('unexplained abstention')
    return dict(s=s, label=label, reasons=reasons, witness=witness, free=free,
                bounds=bounds, box=box, pixels=area.size, missing=missing,
                ambiguous=ambiguous, foreground=foreground, boundary=boundary,
                min_lower=float(lower.min()) if len(lower) else None)


def measure(qmap, b):
    """Record probe timings separately, then recheck the input in reverse order."""
    if (qmap.shape != (HEIGHT, WIDTH) or qmap.dtype != np.uint8 or
            not np.isfinite(b) or np.any(((qmap < 8) | (qmap > 100)) &
                                        (qmap != NONE) & (qmap != MANY))):
        raise ValueError('invalid camera or disparity')
    start = perf_counter()
    data = endpoints(qmap, b)
    times = dict(prepare_s=perf_counter() - start, probe_s=[])
    results = []
    for s in LANES:
        start = perf_counter()
        results.append(probe(s, b, qmap, data))
        times['probe_s'].append(perf_counter() - start)
    reverse = [probe(s, b, qmap, data) for s in reversed(LANES)]
    if results != reverse[::-1]:
        raise ValueError('probe order dependence')
    summary = dict(missing=int(np.count_nonzero(qmap == NONE)),
                   ambiguous=int(np.count_nonzero(qmap == MANY)),
                   unique=int(np.count_nonzero((qmap > NONE) & (qmap < MANY))))
    return dict(summary=summary, probes=results), times
