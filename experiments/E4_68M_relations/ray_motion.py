"""M8. Directed normal flow hypotheses for a stationary decision camera.

Only sparse public ray depths through frame 48 are used. No instance IDs.
A measured range change can come from occlusion or surface replacement.
"""
from typing import NamedTuple

import numpy as np

from experiments.E4_68F_relations.score import check
from experiments.E4_68F_relations.relook import motion_basis

TIMES = (24, 36, 42)
FRAMES = tuple(range(24, 49))
METHODS = ('ray', 'normal', 'late_ray', 'late_normal')


class Estimates(NamedTuple):
    point: np.ndarray
    normal: np.ndarray
    normal_valid: np.ndarray
    valid: np.ndarray
    observed: np.ndarray
    delta: np.ndarray
    motion: dict
    mask: dict
    plane: np.ndarray
    action: np.ndarray


def adjacent(points, valid, axis):
    """Select closer of two adjacent measurements, no wrapping or invented neighbours."""
    directions, lengths = [], []
    for step in (-1, 1):
        ok = valid & np.roll(valid, step, axis)
        border = [slice(None)]*valid.ndim
        border[axis] = 0 if step == 1 else -1
        ok[tuple(border)] = False
        diff = np.roll(points, step, axis)-points
        directions.append(diff)
        lengths.append(np.where(ok, np.linalg.norm(diff, axis=-1), np.inf))
    return (np.where((lengths[0] <= lengths[1])[..., None], *directions),
            np.isfinite(np.minimum(*lengths)))


def orientations(point, valid, plane):
    """Local normals projected into the motion plane. Sign is arbitrary."""
    grid = point.reshape(len(point), 30, 52, 3)
    keep = valid.reshape(grid.shape[:-1])
    h, a = adjacent(grid, keep, 2)
    v, b = adjacent(grid, keep, 1)
    raw = np.cross(h, v).reshape(point.shape)
    xy = raw @ plane
    mag = np.linalg.norm(xy, axis=-1)
    ok = (a & b).reshape(valid.shape) & (mag > np.linalg.norm(raw, axis=-1)*1.e-6)
    normal = np.divide(xy, mag[..., None], where=ok[..., None], out=np.zeros_like(xy))
    return normal, ok


def project(d, direction):
    """Normal component of a putative same-ray displacement."""
    return direction[:,None]*(d*direction[:,None]).sum(-1, keepdims=True)


def estimate(public):
    pose = public['pose'][:, FRAMES]
    check(np.allclose(pose, np.eye(4), rtol=0, atol=1.e-8), 'stationary camera required')
    z = public['z'][:, FRAMES].reshape(len(pose), len(FRAMES), 1560).astype(float)
    valid = public['valid'][:, FRAMES].reshape(z.shape)
    check(valid.dtype == bool and np.isfinite(z).all() and (z >= 0.).all()
          and np.array_equal(z > 0, valid), 'depth validity')
    action = public['action'].astype(float)
    bases = np.stack([motion_basis(row) for row in action])
    plane = bases@bases.transpose(0, 2, 1)
    y,x = np.divmod(np.arange(1560),52)
    pix = np.stack((x*12+6, y*12+6, np.ones_like(x)), -1)
    rays = pix@np.linalg.inv(public['k'].astype(float)).transpose(0,2,1)
    point = z[:, -1, :, None]*rays
    normals, ok = orientations(point, valid[:, -1], plane)
    observed = valid[:, -1:] & valid[:, :-1]
    delta = np.where(observed, z[:, :-1]-z[:, -1:], 0.)
    positions = np.asarray(TIMES)-FRAMES[0]
    ray = delta[:, positions, :, None]*rays[:, None]
    # Recent median of six backward secants, in metres per frame. No partial window.
    speeds = delta[:, -6:]/np.arange(6,0,-1)[None,:,None]
    secant = np.median(speeds, axis=1, keepdims=True)
    late = (secant*(48-np.asarray(TIMES))[None,:,None])[...,None]*rays[:,None]
    direct = observed[:,positions].all(1)
    recent = observed[:,-6:].all(1)
    mask = dict(ray=direct, normal=direct & ok, late_ray=recent, late_normal=recent & ok)
    motion = dict(ray=ray, normal=project(ray, normals), late_ray=late,
                  late_normal=project(late, normals))
    return Estimates(point, normals, ok, valid[:, -1], observed, delta, motion, mask, plane, action)
