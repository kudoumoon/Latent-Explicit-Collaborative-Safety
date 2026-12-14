"""Distance selection and continuous geometric tests."""
import numpy as np


def select_sphere(points, center, radius):
    if radius <= 0:
        raise ValueError("radius must be positive")
    return np.linalg.norm(points - np.asarray(center), axis=1) <= radius


def select_axial(axial_depth, radius):
    return axial_depth <= radius


def segment_point_distance(a, b, points):
    """Minimum distance from every point to an entire line segment."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    length2 = float(ab @ ab)
    if length2 == 0:
        return np.linalg.norm(points - a, axis=1)
    t = np.clip(((points - a) @ ab) / length2, 0, 1)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def segment_aabb_hit(a, b, lower, upper):
    """Exact segment versus axis-aligned box intersection using slab intervals."""
    a, b, lower, upper = map(lambda x: np.asarray(x, float), (a, b, lower, upper))
    direction = b - a
    t0, t1 = 0.0, 1.0
    for axis in range(len(a)):
        if abs(direction[axis]) < 1e-12:
            if a[axis] < lower[axis] or a[axis] > upper[axis]:
                return False
            continue
        near = (lower[axis] - a[axis]) / direction[axis]
        far = (upper[axis] - a[axis]) / direction[axis]
        t0 = max(t0, min(near, far))
        t1 = min(t1, max(near, far))
        if t0 > t1:
            return False
    return True


def swept_aabb_hit(path, aabbs, radius):
    """Conservative swept sphere against known AABBs; may yield false positives."""
    for a, b in zip(path[:-1], path[1:]):
        for lower, upper in aabbs:
            if segment_aabb_hit(a, b, np.asarray(lower) - radius, np.asarray(upper) + radius):
                return True
    return False
