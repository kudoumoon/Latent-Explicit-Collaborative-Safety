"""Per-image metric pose conditional on one fixed, fronto-parallel plane.

No renderer, command, room metadata or temporal state enters this module.
Angles are in degrees, positive yaw looks towards the right. Pixel indices
refer to pixel centres. The scores used for selecting a solution are retained.
"""
import math

import cv2
import numpy as np


F = 640 * 480 / 720
CX, CY = 415.5, 239.5
FIT_ROWS = (120, 240, 360)
CHECK_ROWS = (60, 420)
COLS = tuple(range(112, 721, 76))
LIMITS = np.array([.68, .15, 4.])
E = .015
ANGLE_E = .5


def project(u, v, depth, pose):
    """Historical image points on the plane to test-image pixel centres."""
    x, y, angle = pose
    s, c = math.sin(math.radians(angle)), math.cos(math.radians(angle))
    a, b = (u - CX) * depth / F - x, depth - y
    z = a * s + b * c
    if np.any(z <= 0.):
        raise ValueError('nonpositive optical depth')
    return CX + F * (a * c - b * s) / z, CY + (v - CY) * depth / z


def correlation(search, template):
    """ZNCC and validity. OpenCV assigns 1 to constant templates by default."""
    h, w = template.shape
    size = (search.shape[0] - h + 1, search.shape[1] - w + 1)
    if template.max() == template.min():
        return np.zeros(size), np.zeros(size, dtype=bool)
    # Exact test on both operands, including each individual candidate window.
    total, square = cv2.integral2(search, sdepth=cv2.CV_64F, sqdepth=cv2.CV_64F)

    def sums(arr):
        return arr[h:, w:] - arr[:-h, w:] - arr[h:, :-w] + arr[:-h, :-w]

    valid = h * w * sums(square) > sums(total) ** 2
    values = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    if not np.isfinite(values).all():
        raise FloatingPointError('nonfinite correlation')
    return values, valid


def peaks(reference, template, depth, scale, y, angle):
    """All horizontal local maxima, including one-sided boundary peaks."""
    radius = min(math.floor(LIMITS[0] * F / (depth * scale)), 304 // scale)
    search = reference[96 // scale:384 // scale, 304 // scale - radius:528 // scale + radius]
    scores, valid = correlation(search, template)
    values = np.where(valid[0], scores[0], -2.)
    keep = (valid[0] & (values >= np.r_[-2., values[:-1]])
            & (values >= np.r_[values[1:], -2.]))
    return [(float(values[i]), float((i - radius) * scale * depth / F), y, angle)
            for i in np.flatnonzero(keep)]


def initial_poses(reference, target, depth):
    """Rectify only forward motion and yaw. Lateral motion is then a shift."""
    ref, image = [cv2.resize(a, (208, 120), interpolation=cv2.INTER_AREA)
                  for a in (reference, target)]
    v, u = np.mgrid[24:96, 76:132] * 4. + 1.5
    maxima = []
    for j in range(-3, 4):
        y = j * .04
        for angle in range(-3, 4):
            px, py = project(u, v, depth, (0., y, angle))
            values = cv2.remap(image, ((px - 1.5) / 4).astype(np.float32),
                               ((py - 1.5) / 4).astype(np.float32), cv2.INTER_LINEAR)
            maxima.extend(peaks(ref, values, depth, 4, y, angle))
    selected = []
    for score, x, y, angle in sorted(maxima, key=lambda k: (-k[0], *k[1:])):
        if all(abs(x - other['pose'][0]) >= .04 for other in selected):
            selected.append(dict(pose=[x, y, angle], score=score))
            if len(selected) == 3:
                break
    return selected


def subpixel(line, k):
    if k == 0 or k == len(line) - 1:
        return 0.
    a, b, c = map(float, line[k-1:k+2])
    if b <= max(a, c):
        return 0.
    return .5 * (a - c) / (a - 2 * b + c)


def local_match(search, template, margin):
    scores, valid = correlation(search, template)
    if not valid.any():
        return dict(reason='constant')
    i, j = np.unravel_index(np.where(valid, scores, -2.).argmax(), scores.shape)
    score = float(scores[i, j])
    dx, dy = int(j) - margin, int(i) - margin
    if max(abs(dx), abs(dy)) == margin:
        return dict(reason='edge', score=score, offset=[dx, dy])
    if valid[i, j-1:j+2].all():
        dx += subpixel(scores[i], j)
    if valid[i-1:i+2, j].all():
        dy += subpixel(scores[:, j], i)
    return dict(reason='weak' if score < .55 else None, score=score, offset=[dx, dy])


def blocks(reference, target, depth, pose, checking=False):
    """Inverse sample the test image into fixed historical windows."""
    rows, half, margin = (CHECK_ROWS, 16, 4) if checking else (FIT_ROWS, 24, 8)
    centres = [(c, r) for r in rows for c in COLS]
    v, u = np.mgrid[-half-margin:half+margin, -24-margin:24+margin]
    anchors = np.asarray(centres)[:, :, None, None]
    px, py = project(u + anchors[:, 0], v + anchors[:, 1], depth, pose)
    valid = ((px >= 0) & (px <= 831) & (py >= 0) & (py <= 479)).all(axis=(1, 2))
    height, width = v.shape
    images = cv2.remap(target, px.reshape(-1, width).astype(np.float32),
                       py.reshape(-1, width).astype(np.float32), cv2.INTER_LINEAR)
    records = []
    for pos, (c, r) in enumerate(centres):
        if valid[pos]:
            patch = reference[r-half:r+half, c-24:c+24]
            match = local_match(images[pos*height:(pos+1)*height], patch, margin)
        else:
            match = dict(reason='outside')
        records.append(dict(c=c, r=r, **match))
    return records


def spread(matches, rows, count):
    return (len(matches) >= 8 and min(sum(m['r'] == r for m in matches) for r in rows) >= count
            and max(m['c'] for m in matches) - min(m['c'] for m in matches) >= 304)


def refine(reference, target, depth, start):
    """Two fixed rounds. No failure can be replaced with the restricted model."""
    from scipy.optimize import least_squares

    pose = np.array(start, dtype=float)
    trace = []
    for _ in range(2):
        matches = blocks(reference, target, depth, pose)
        step = dict(blocks=matches)
        trace.append(step)
        selected = [m for m in matches if m['reason'] is None]
        if not spread(selected, FIT_ROWS, 1):
            return dict(trace=trace, reason='fit_support')
        u, v = np.asarray([(m['c']-.5, m['r']-.5) for m in selected]).T
        dx, dy = np.asarray([m['offset'] for m in selected]).T
        observed = np.array(project(u + dx, v + dy, depth, pose))

        def residual(trial):
            return (np.array(project(u, v, depth, trial)) - observed).ravel()

        fit = least_squares(residual, pose, method='trf', bounds=(-LIMITS, LIMITS),
                            loss='huber', f_scale=1., x_scale=1., max_nfev=60,
                            gtol=1e-8, ftol=1e-8, xtol=1e-8)
        if not all(np.isfinite(a).all() for a in (fit.x, fit.fun, fit.jac)):
            raise FloatingPointError('nonfinite fit')
        errors = np.linalg.norm(fit.fun.reshape(2, -1), axis=0)
        for match, error in zip(selected, errors, strict=True):
            match['residual'] = float(error)
        pose = fit.x
        rank = int(np.linalg.matrix_rank(fit.jac))
        step.update(pose=pose.tolist(), status=int(fit.status), rank=rank,
                    active=fit.active_mask.tolist(), evaluations=fit.nfev)
        if not fit.success or fit.active_mask.any() or rank != 3:
            return dict(trace=trace, reason='degenerate_or_unconverged')
        if not spread([m for m in selected if m['residual'] <= 2.], FIT_ROWS, 1):
            return dict(trace=trace, reason='fit_residual')
    return dict(trace=trace, pose=pose.tolist(), reason=None)


def verify(reference, target, depth, pose):
    matches = blocks(reference, target, depth, pose, checking=True)
    supported = [m for m in matches if m['reason'] is None and math.hypot(*m['offset']) <= 2.]
    return dict(checks=matches, support=len(supported),
                mean=float(np.mean([m['score'] for m in supported])) if supported else None,
                reason=None if spread(supported, CHECK_ROWS, 3) else 'check_support')


def choose(candidates):
    valid = [c for c in candidates if c['reason'] is None]
    if not valid:
        return dict(reason='no_supported_fit', pose=None)
    # Stable tie break preserves the initial score and position order.
    valid.sort(key=lambda c: (-c['support'], -c['mean']))
    first = valid[0]
    for other in valid[1:]:
        dx, dy, da = np.subtract(first['pose'], other['pose'])
        if (first['support'] - other['support'] <= 1 and abs(first['mean'] - other['mean']) <= .03
                and (math.hypot(dx, dy) > E or abs(da) > ANGLE_E)):
            return dict(reason='ambiguous', pose=None)
    return dict(reason=None, pose=first['pose'])


def estimate(history_rgb, axial_depth, test_rgb):
    """Return both estimators and the complete per-candidate fitting record."""
    if any(a.shape != (480, 832, 3) or a.dtype != np.uint8 for a in (history_rgb, test_rgb)):
        raise ValueError('expected two native 832x480 RGB images')
    if axial_depth.shape != (60, 80):
        raise ValueError('expected 80x60 axial depth')
    patch = axial_depth[26:34, 36:44]
    if not np.isfinite(patch).all() or np.min(patch) <= 0 or np.ptp(patch) > 1e-6:
        return dict(depth=None, baseline=dict(reason='missing_anchor', pose=None, raw=None),
                    main=dict(reason='missing_anchor', pose=None), candidates=[])
    depth = float(np.median(patch))
    reference, target = [cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) for img in (history_rgb, test_rgb)]
    shifts = peaks(reference, target[96:384, 304:528], depth, 1, 0., 0.)
    if shifts:
        score, x, y, angle = max(shifts, key=lambda k: k[0])
        raw = [x, y, angle]
        check = verify(reference, target, depth, raw)
        baseline = dict(score=score, raw=raw, pose=raw if check['reason'] is None else None, **check)
    else:
        baseline = dict(reason='no_texture', raw=None, pose=None)
    candidates = []
    for initial in initial_poses(reference, target, depth):
        fit = refine(reference, target, depth, initial['pose'])
        if fit['reason'] is None:
            fit.update(verify(reference, target, depth, fit['pose']))
        candidates.append(dict(initial=initial, **fit))
    return dict(depth=depth, baseline=baseline, main=choose(candidates), candidates=candidates)
