"""Action-distance surface coverage with an exact, directly queried V2 free band."""
from copy import copy
from dataclasses import replace
from time import perf_counter_ns
import numpy as np

from .band import MASK_BYTES, anchor, band_rows, bound, decode, encode
from .spatial import (Body, Config, EPS, FREE, HEADER, SURF, SpatialMemory,
                      _array, _norm2, distances)
from .witness import directions

ARMS = ('v2', 'pool', 'clip', 'xyz', 'xy', 'body96', 'v3')
LIMIT = 19520


def project_body(points, height=1.):
    """Transform measured xyz to distances from planar paths, without moving records."""
    projected = np.array(points, dtype=float, copy=True)
    projected[:, 2] = np.maximum(np.abs(projected[:, 2] - height) - Body.half, 0.)
    return projected


def missing_count(data, origin, needed):
    """Probe only presence bits. Out-of-band requests have no support."""
    local = needed - anchor(origin)
    valid = np.all((local >= 0) & (local < [41, 41, 7]), axis=1)
    x, y, z = local[valid].T
    ids = (x*41 + y)*7 + z
    mask = np.frombuffer(data, np.uint8, count=MASK_BYTES)
    present = (mask[ids >> 3] >> (7 - ids % 8)) & 1
    return len(needed) - int(present.sum())


def farthest(features, first, k):
    """Farthest-first traversal, with deterministic ties and no duplicate indices."""
    if not 0 < k <= len(features):
        raise ValueError('invalid coverage budget')
    best = np.full(len(features), np.inf)
    chosen = np.empty(k, dtype=int)
    idx = first
    for i in range(k):
        chosen[i] = idx
        delta = features - features[idx]
        np.minimum(best, np.einsum('ij,ij->i', delta, delta), out=best)
        best[idx] = -1.
        idx = int(best.argmax())
    return chosen


def select(points, eye, rays, slots, arm):
    """Always return original point indices. A fan fills capacity beyond active points."""
    phi = project_body(points)
    active = np.flatnonzero(phi[:, 2] <= Body.radius + EPS)
    if arm in ('v2', 'pool', 'clip') or len(active) < slots:
        scores = np.minimum.reduce([distances(points, np.array([eye, eye + 3.*r])) for r in rays])
        fan = np.argsort(scores, kind='stable')
        if arm in ('v2', 'pool'):
            return fan[:slots]
        is_active = phi[fan, 2] <= Body.radius + EPS
        if arm == 'clip':
            return np.r_[fan[is_active], fan[~is_active]][:slots]
        return np.r_[active, fan[~is_active]][:slots]
    if len(active) == slots:
        return active
    first = int(_norm2(phi[active] - [eye[0], eye[1], 0.]).argmin())
    feature = points if arm == 'xyz' else points[:, :2] if arm == 'xy' else phi
    return active[farthest(feature[active], first, slots)]


def radius(full, selected):
    """Offline radius for all active points. Never fed to the decision rule."""
    points = project_body(full.surface['p'])
    active = points[points[:, 2] <= Body.radius + EPS]
    if not len(active):
        return None
    chosen = project_body(selected.surface['p'])
    nearest = np.full(len(active), np.inf)
    for p in chosen:
        np.minimum(nearest, _norm2(active-p), out=nearest)
    return float(np.sqrt(nearest.max()))


class CoverMemory:
    """One recurrent state; the large temporary update pool is released each tick."""
    def __init__(self, arm='v3'):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self._core = SpatialMemory(Config(slots=100000, free_slots=100000, rank='movement'))
        self._data = b''

    def snapshot(self):
        s = self._core.snapshot()
        if s.reason:
            return s
        return replace(s, free=decode(self._data, s.origin, s.tick, 'band'))

    def query(self, cid, path, body=Body()):
        if body != Body():
            raise ValueError('requires default capsule')
        s = self._core.snapshot()
        return s._query(cid, path, body, False,
                        lambda needed: missing_count(self._data, s.origin, needed))

    def commit(self, action_id, executed):
        return self._core.commit(action_id, executed)

    def update(self, obs, command):
        event, _ = self._step(obs, command)
        return event

    def _step(self, obs, command):
        start = perf_counter_ns()
        if (not obs.pose_ok or obs.depth is None or obs.depth.shape != (60, 80)
                or obs.camera_to_world is None or not np.isfinite(obs.camera_to_world).all()):
            raise ValueError('requires a valid pose and 80x60 frame')
        eye = obs.camera_to_world[:3, 3]
        anchor(eye)
        rays = directions(command)
        staged = copy(self._core)
        staged._state = self.snapshot()
        line = np.array([eye, eye + 3.*rays[0]])
        domain = np.array([eye, eye + .90*rays[0]])
        event = staged.update(obs, {'movement': line}, domain_path=domain)
        if 'invalid' in event:
            raise ValueError(event['invalid'])
        if event['cap_free'] or event['cap_surface']:
            raise RuntimeError('temporary pool shortfall')
        full = staged.snapshot()
        free = band_rows(full.free)
        data = encode(free, full.origin, full.tick, 'band')
        if len(data) > bound()[1]:
            raise RuntimeError('band overflow')
        slots = 96 if self.arm in ('v2', 'body96') else (LIMIT-HEADER-len(data))//SURF.itemsize
        ids = select(full.surface['p'], eye, rays, slots, self.arm)
        surface = _array(full.surface[ids])
        payload = HEADER + surface.nbytes + len(data)
        if payload > LIMIT:
            raise RuntimeError('state exceeds memory limit')
        staged._state = replace(full, surface=surface, free=_array(np.empty(0, FREE)))
        self._core, self._data = staged, data
        event.update(slots=slots, workspace_payload=full.payload, surface=len(surface),
                     free=len(free), free_bytes=len(data), payload=payload,
                     cap_surface=len(full.surface)-len(surface), update_ns=perf_counter_ns()-start)
        return event, full
