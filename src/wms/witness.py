"""Retain first contact and first strict penetration witnesses per direction.

Only the measured world-space records survive. The two thresholds, contact
tolerance and body are those of SpatialMemory's default-body query.
"""
from dataclasses import replace
import numpy as np

from .spatial import Body, Config, EPS, SpatialMemory, _array, distances


def directions(command):
    u = np.asarray(command, dtype=float)
    if (u.shape != (3,) or not np.isfinite(u).all() or u[2] != 0.
            or abs(np.linalg.norm(u) - 1.) > 1e-10):
        raise ValueError("expected a horizontal unit command")
    angles = np.arange(16) * np.pi / 8.
    a, b = np.cos(angles), np.sin(angles)
    return np.column_stack((u[0]*a-u[1]*b, u[1]*a+u[0]*b, np.zeros_like(a)))


def boundary_ids(points, origin, rays, *, contact=True):
    """Indices into the ordered records. No witness is returned for an empty ray."""
    relative = points - origin
    dz2 = np.maximum(np.abs(relative[:, 2]) - Body.half, 0.)**2
    x, y = relative[:, 0], relative[:, 1]
    selected = set()
    for dx, dy, _ in rays:
        along = x*dx + y*dy
        cross2 = (x*dy - y*dx)**2 + dz2
        for strict in ((True, False) if contact else (True,)):
            radius = Body.radius + (-EPS if strict else EPS)
            square = radius**2 - cross2
            offset = np.sqrt(np.maximum(square, 0.))
            hit = ((square > 0.) & (along + offset > 0.) if strict else
                   (square >= 0.) & (along + offset >= 0.))
            if hit.any():
                entry = np.where(hit, np.maximum(along - offset, 0.), np.inf)
                selected.add(int(entry.argmin()))
    return np.array(sorted(selected), dtype=np.int64)


class WitnessMemory(SpatialMemory):
    """Per-tick CPU workspace is separate from the persistent evidence budget."""
    def __init__(self, slots=256, free_slots=1600, *, arm='dual'):
        if arm not in ('dual', 'inner', 'ray', 'fan', 'fixed', 'ball'):
            raise ValueError('unknown intervention')
        if slots < 32:
            raise ValueError('reserve room for two witnesses per direction')
        self.arm = arm
        self.budget = Config(slots=slots, free_slots=free_slots, rank='movement')
        super().__init__(replace(self.budget, slots=100000, free_slots=100000))

    def update(self, obs, command):
        event, _ = self._step(obs, command)
        return event

    def _step(self, obs, command, *, fixed_domain=False):
        """The extra return value is for the one-step audit, never fed back."""
        rays = directions(command)
        eye = obs.camera_to_world[:3, 3]
        line = np.array([eye, eye + 3.*rays[0]])
        domain = None if fixed_domain or self.arm == 'ball' else np.array([eye, eye + .90*rays[0]])
        event = super().update(obs, {'movement': line}, domain_path=domain)
        if 'invalid' in event:
            return event, self._state
        if event['cap_free'] or event['cap_surface']:
            raise RuntimeError('workspace cap reached before selection')
        full = self.snapshot()
        points = full.surface['p']
        keep = np.empty(0, dtype=np.int64)
        order = np.arange(len(points))
        if self.arm == 'fan':
            cost = np.minimum.reduce([distances(points, np.array([eye, eye + 3.*d])) for d in rays])
            order = np.argsort(cost, kind='stable')
        elif self.arm != 'ray':
            basis = directions([1., 0., 0.]) if self.arm == 'fixed' else rays
            keep = boundary_ids(points, eye, basis, contact=self.arm != 'inner')
            order = np.concatenate([keep, order[~np.isin(order, keep)]])
        ids = order[:self.budget.slots]
        self._state = replace(full, config=self.budget, surface=_array(full.surface[ids]),
                              free=_array(full.free[:self.budget.free_slots]))
        kept = self._state
        event.update(surface=len(kept.surface), free=len(kept.free), payload=kept.payload,
                     workspace_payload=full.payload, witnesses=len(keep),
                     promoted=int((keep >= self.budget.slots).sum()),
                     cap_surface=len(full.surface)-len(ids), cap_free=len(full.free)-len(kept.free))
        return event, full
