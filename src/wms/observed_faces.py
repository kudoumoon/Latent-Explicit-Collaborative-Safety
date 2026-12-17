"""Finite vertical faces for level Sweep. No simulator geometry is queried here."""
from math import pi

import numpy as np

from .camera import backproject, color_labels
from .geometry import select_sphere
from .sweep import sweep_distance


def observe(frame, label, axis, stride, radius, center_z):
    """Extract a face-on marker in a controlled view. No unseen extent is added."""
    cloud = backproject(frame, stride=stride)
    mask = select_sphere(cloud['points'], frame['eye'], radius)
    points = cloud['points'][mask & (color_labels(cloud['colors']) == label)]
    if not len(points) or not np.isfinite(points).all():
        raise ValueError(f'Missing or invalid {label} observations')
    low, high = points.min(axis=0), points.max(axis=0)
    if high[axis] - low[axis] > 1e-5 or not low[2] <= center_z <= high[2]:
        raise ValueError(f'Unsupported {label} face or height: {low}, {high}')
    return dict(lower=low.tolist(), upper=high.tolist(), observed_points=len(points))


def segment(bounds, axis):
    """Position on the normal axis, then limits on the other horizontal axis."""
    lo, hi = bounds['lower'], bounds['upper']
    return lo[axis], lo[1-axis], hi[1-axis]


def clip_faces(faces):
    """Intersect extents with perpendicular observed planes of the same rectangle."""
    clipped = {}
    for names, cross in [('FR', 'LH'), ('LH', 'FR')]:
        lower, upper = (faces[key][0] for key in cross)
        if lower >= upper:
            raise ValueError('Inconsistent plane order')
        for key in names:
            position, a, b = faces[key]
            lo, hi = max(a, lower), min(b, upper)
            if lo > hi:
                raise ValueError(f'Disjoint extent on {key}')
            clipped[key] = (position, lo, hi)
    return clipped


def prepare(objects, views, clip=False):
    """Group finite faces by normal. L and H denote low and high world y."""
    x_faces, y_faces = [], []
    for faces in objects.values():
        if clip:
            if views != 'FRLH':
                raise ValueError('Clipping requires all four observed faces')
            faces = clip_faces(faces)
        for key in views:
            p, a, b = faces[key]
            if key in 'FR':
                x_faces.append((p, a, b))
            elif key in 'LH':
                y_faces.append((p, -b, -a))  # (x, y) -> (y, -x)
            else:
                raise ValueError(key)
    return x_faces, y_faces


def sweep_gap(cmd, radius, geometry):
    """Minimum distance to any supplied face, minus the capsule radius."""
    x_faces, y_faces = geometry
    closest = min(sweep_distance(cmd, f) for f in x_faces)
    if y_faces:
        (x, y, z), heading, speed, yaw, duration = cmd
        rotated = ([y, -x, z], heading - pi/2, speed, yaw, duration)
        closest = min(closest, min(sweep_distance(rotated, f) for f in y_faces))
    return closest - radius
