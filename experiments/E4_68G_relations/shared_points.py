"""G9 supervision and post-seal scoring, never model inputs or ticket addresses.

Parents are zero based. History pairs are (0,1), (0,2), (1,2) in F.prepare
order. For each physical point p, delta_a = gap_ia - gap_ka, double_ab =
delta_a - delta_b. Bounds are formed in float64 before any training cast.
A patch shared by multiple pixels gets the weight of one patch in either loss.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_68F_relations.score import digest, equal_alt
from experiments.E4_68F_relations.targets import (
    DISPATCHES, PATCHES, Pack, dispatch_keys, indexed, require,
)


PARENTS = 13
SCALE_M = .20
GRID = (3, DISPATCHES, PATCHES)
HISTORIES = ((0, 1), (0, 2), (1, 2))


def _bounds(lower, upper, pairs):
    """Each subtraction uses opposite endpoints, always on the same pixel."""
    lo = np.stack([lower[i] - upper[k] for i, k in HISTORIES])
    hi = np.stack([upper[i] - lower[k] for i, k in HISTORIES])
    a, b = pairs.T
    return (lo, hi), (lo[:, a] - hi[:, b], hi[:, a] - lo[:, b])


def _weights(patch):
    """Inverse multiplicity on the CPU. No indexed accumulation on the GPU."""
    ids, inverse, counts = np.unique(patch, return_inverse=True, return_counts=True)
    require(len(ids) > 0, 'no shared points with a valid decision centre')
    return 1. / (len(ids) * counts[inverse])


@dataclass(frozen=True)
class _DevicePoints:
    parent: int
    patch: torch.Tensor
    pairs: torch.Tensor
    weight: torch.Tensor
    delta: tuple
    double: tuple


@dataclass(frozen=True)
class SharedPoints:
    parent: int
    patch: np.ndarray       # [P], repeated when several physical pixels share a block
    lower: np.ndarray       # [3,34,P], metres
    upper: np.ndarray
    pairs: np.ndarray       # [16,2], action indices in dispatch order
    covered: np.ndarray     # [P], valid decision centre in all three histories
    pixel_depth: np.ndarray = None    # scorer only [P,3], x, y, axial depth in metres
    center_active: np.ndarray = None  # scorer only [3,P], centre has active identity

    def __post_init__(self):
        n = self.patch.size
        require(self.patch.shape == (n,) and n > 0 and self.patch.dtype.kind in 'iu'
                and (self.patch >= 0).all() and (self.patch < PATCHES).all(), 'point patch')
        require(self.covered.shape == (n,) and self.covered.dtype == bool,
                'decision centre coverage')
        if self.pixel_depth is not None:
            require(self.pixel_depth.shape == (n, 3) and np.isfinite(self.pixel_depth).all()
                    and (self.pixel_depth[:, 2] > 0).all(), 'pixel and axial depth')
        if self.center_active is not None:
            require(self.center_active.shape == (3, n) and self.center_active.dtype == bool,
                    'centre part identity')
        require(self.lower.shape == self.upper.shape == (3, DISPATCHES, n)
                and np.isfinite(self.lower).all() and np.isfinite(self.upper).all()
                and (self.lower <= self.upper).all(), 'point intervals')
        require(self.pairs.shape == (16, 2) and self.pairs.dtype.kind in 'iu'
                and (self.pairs[:, 0] < self.pairs[:, 1]).all()
                and (self.pairs >= 2).all() and (self.pairs < DISPATCHES).all()
                and len(np.unique(self.pairs, axis=0)) == 16, 'equal ALT roster')

    def bounds(self):
        return _bounds(self.lower.astype(np.float64, copy=False),
                       self.upper.astype(np.float64, copy=False), self.pairs)

    def to(self, device, dtype=torch.float32):
        """Cache once per training fold. Uncovered points never enter a loss."""
        patch = self.patch[self.covered]
        weights = _weights(patch)

        def tensor(x):
            return torch.as_tensor(x, device=device, dtype=dtype)

        delta, double = [tuple(tensor(x[..., self.covered]) for x in interval)
                         for interval in self.bounds()]
        return _DevicePoints(self.parent, torch.as_tensor(patch, device=device, dtype=torch.long),
                             torch.as_tensor(self.pairs, device=device, dtype=torch.long),
                             tensor(weights), delta, double)


def _relation(pack, base, key, keys, bank):
    """Select the action-independent auxiliary grid, including dual flags 2|1."""
    scoring = base + 'scoring/'
    with pack.member(scoring + f'relations/{key}.npz') as f, np.load(
            f, allow_pickle=False) as z:
        require(z['candidate_keys'].astype(str).tolist() == keys, 'candidate dispatch order')
        txy, flags = z['txy'], z['source_flags']
        require(txy.ndim == 2 and txy.shape[1] == 3 and txy.dtype.kind in 'iu'
                and flags.shape == (len(txy),) and flags.dtype.kind in 'iu'
                and np.isin(flags, [1, 2, 3]).all(), 'site roster')
        use = (txy[:, 0] == 48) & ((flags & 2) != 0)
        xy = txy[use, 1:].astype(np.int64)
        n = len(xy)
        require(n > 0 and len(np.unique(xy, axis=0)) == n and (xy >= 0).all()
                and (xy < [624, 360]).all(), 'auxiliary pixels')
        depth, local, position, speed, upper = (
            z[k][use].astype(np.float64) for k in
            ('depth_m', 'part_local_m', 'at_decision_m', 'motion_speed_bound_m_s', 'synced_min_m'))
        velocity = z['velocity_xy_m_s'].astype(np.float64)
    require(depth.shape == speed.shape == (n,) and local.shape == position.shape == (n, 3)
            and velocity.shape == (DISPATCHES, 2) and upper.shape == (n, DISPATCHES)
            and all(np.isfinite(x).all() for x in (depth, local, position, speed, upper, velocity))
            and (depth > 0).all() and (speed >= 0).all(), 'physical point or motion')
    # The public bank uses camera axes. Its Gram matrix is independent of the
    # change of orthonormal basis to the scorer plane. The duration is one second.
    require(np.allclose(velocity @ velocity.T, bank @ bank.T, atol=1e-6, rtol=0.),
            'candidate velocity and action bank')
    with pack.member(scoring + f'object_poses/{key}.npz') as f, np.load(
            f, allow_pickle=False) as z:
        active_id = z['active_id'].item()
    with pack.member(scoring + f'instance_masks/{key}.npz') as f, np.load(
            f, allow_pickle=False) as z:
        instance = z['instance']
        require(instance.shape == (49, 360, 624)
                and (instance[48, xy[:, 1], xy[:, 0]] == active_id).all(),
                'active part at auxiliary pixel')
        u, v = (xy // 12 * 12 + 6).T
        center_active = instance[48, v, u] == active_id
    # 1,921 uniform samples in one second. Speed of the object can differ
    # between histories, even though its decision pose and the actions coincide.
    margin = (speed[:, None] + np.linalg.norm(velocity, axis=1)[None]) / 3840 + 6e-6
    return dict(xy=xy, depth=depth, local=local, position=position, active=active_id,
                velocity=velocity, lower=(upper - margin).T, upper=upper.T,
                center_active=center_active)


def _parent(pack, parent, actions, valid):
    base = f'Sample_{parent + 1:06d}/'
    lineage = pack.read(base + 'metadata/lineage.json')['histories']
    requests = indexed(pack.read(base + 'actions/request.json')['requests'], 'history_key')
    require(len(lineage) == len(requests) == 3 and len({r['parent_key'] for r in lineage}) == 1
            and {r['history_key'] for r in lineage} == set(requests), 'parent history keys')
    with pack.member(base + 'actions/candidates.npy') as f:
        bank = np.load(f, allow_pickle=False).astype(np.float64)
    require(bank.shape == (DISPATCHES, 3) and np.isfinite(bank).all()
            and np.array_equal(actions, np.broadcast_to(bank, actions.shape)),
            'public action bank and triad')
    require(np.array_equal(valid[0], valid[1]) and np.array_equal(valid[0], valid[2]),
            'inconsistent decision validity')
    pairs = equal_alt(bank)
    surfaces = []
    for row in lineage:
        key = row['history_key']
        req = requests[key]
        require((row['family'], row['split'], row['query_frame']) == ('F3', 'train', 48)
                and row['request_key'] == req['request_key'], 'F3 training lineage')
        surfaces.append(_relation(pack, base, key, dispatch_keys(req), bank))
    ref = surfaces[0]
    for left in range(2):
        for right in range(left + 1, 3):
            a, b = surfaces[left], surfaces[right]
            require(all(np.array_equal(a[k], b[k]) for k in ('active', 'xy', 'depth', 'velocity')),
                    'shared part, pixels, depth or velocity')
            require(all(np.max(np.abs(a[k] - b[k])) < 1.e-6 for k in ('local', 'position')),
                    'physical point identity')
    x, y = ref['xy'].T
    patch = y // 12 * 52 + x // 12
    return SharedPoints(parent, patch, np.stack([r['lower'] for r in surfaces]),
                        np.stack([r['upper'] for r in surfaces]), pairs, valid[0, patch],
                        np.column_stack((ref['xy'], ref['depth'])),
                        np.stack([r['center_active'] for r in surfaces]))


def load_points(root, parents, actions, valid):
    """Trusted allow-list reader. The caller must restrict parents before opening data."""
    ids = list(parents)
    require(ids and all(isinstance(i, (int, np.integer)) and not isinstance(i, bool)
                        and 0 <= i < PARENTS for i in ids)
            and len(set(ids)) == len(ids), 'parent allow-list')
    actions, valid = np.asarray(actions), np.asarray(valid)
    if valid.shape == (39, 49, 30, 52):
        valid = valid[:, 48].reshape(39, PATCHES)
    require(valid.shape == (39, PATCHES) and valid.dtype == bool
            and actions.shape == (39, DISPATCHES, 3), 'public actions and valid centres')
    pack = Pack(Path(root))
    result = {}
    for i in ids:
        parent = int(i)
        s = slice(3 * parent, 3 * parent + 3)
        result[parent] = _parent(pack, parent, actions[s], valid[s])
    return result


def _fold(fold, train):
    require(isinstance(fold, (int, np.integer)) and not isinstance(fold, bool)
            and 0 <= fold < 4, 'outer fold')
    return [p for p in range(PARENTS) if (p % 4 != fold) == train]


def load_train_points(root, fold, actions, valid):
    """Training entry point. Never constructs the evaluation fold's target arrays."""
    loaded = load_points(root, _fold(fold, True), actions, valid)
    return {p: replace(r, pixel_depth=None, center_active=None) for p, r in loaded.items()}


def load_score_points(root, fold, actions, valid, prediction, expected_sha):
    """Scorer only. Supply a prediction artifact and hash from its earlier seal."""
    require(digest(Path(prediction)) == expected_sha, 'sealed prediction hash')
    return load_points(root, _fold(fold, False), actions, valid)


def point_loss(distance, target):
    """Return differentiable scalar (delta, double) for one training parent."""
    require(tuple(distance.shape) == GRID and distance.is_floating_point(), 'distance shape')
    if isinstance(target, SharedPoints):
        target = target.to(distance.device, distance.dtype)
    require(distance.device == target.weight.device and distance.dtype == target.weight.dtype,
            'point target device or precision')
    values = distance[..., target.patch]
    delta = torch.stack([values[i] - values[k] for i, k in HISTORIES])
    a, b = target.pairs.unbind(1)
    double = delta[:, a] - delta[:, b]

    def loss(x, bounds):
        lo, hi = bounds
        error = torch.maximum(lo - x, x - hi).clamp_min(0.) / SCALE_M
        terms = F.smooth_l1_loss(error, torch.zeros_like(error), reduction='none')
        return (terms * target.weight).sum(-1).mean()

    return loss(delta, target.delta), loss(double, target.double)


def _stats(pred, bounds, target):
    """Macro error weighs blocks equally. Sign and support fields are raw counts."""
    lo, hi = bounds
    keep = target.covered
    all_zero = np.maximum(np.maximum(lo, -hi), 0.)
    zero_all = (all_zero * _weights(target.patch)).sum(-1).mean()
    lo, hi, zero = lo[..., keep], hi[..., keep], all_zero[..., keep]
    require(lo.shape == pred.shape, 'prediction and point bounds')
    error = np.maximum(np.maximum(lo - pred, pred - hi), 0.)
    sign = (lo > 0) | (hi < 0)
    correct = ((lo > 0) & (pred > 0)) | ((hi < 0) & (pred < 0))
    tie = sign & (pred == 0)
    summary = dict(all_n=int(all_zero.size), n=int(error.size), missing=int(all_zero.size-error.size),
                   sign_n=int(sign.sum()), ambiguous=int((~sign).sum()),
                   correct=int(correct.sum()), wrong=int((sign & ~correct & ~tie).sum()),
                   ties=int(tie.sum()), zero_ties=int(sign.sum()),
                   better_zero=int((error < zero).sum()), worse_zero=int((error > zero).sum()),
                   equal_zero=int((error == zero).sum()), zero_all_mae_mm=float(1.e3 * zero_all),
                   mae_mm=None, zero_mae_mm=None, loss=None, block_cells=0, incompatible=0,
                   incompatible_rate=None)
    if error.size:
        patch = target.patch[keep]
        weight = _weights(patch)
        scaled = error / SCALE_M
        terms = np.where(scaled <= 1., .5 * scaled ** 2, scaled - .5)
        order = np.argsort(patch, kind='stable')
        first = np.flatnonzero(np.r_[True, np.diff(patch[order]) != 0])
        left = np.maximum.reduceat(lo[..., order], first, axis=-1)
        right = np.minimum.reduceat(hi[..., order], first, axis=-1)
        summary.update(mae_mm=float(1.e3 * (error * weight).sum(-1).mean()),
                       zero_mae_mm=float(1.e3 * (zero * weight).sum(-1).mean()),
                       loss=float((terms * weight).sum(-1).mean()),
                       block_cells=int(left.size), incompatible=int((left > right).sum()),
                       incompatible_rate=float((left > right).mean()))
    return summary


def point_stats(distance, target, pointwise=False):
    """Independent NumPy float64 recomputation for one sealed OOF parent.

    Uncovered centres are counted and excluded from both paired errors. If all
    are missing, paired metrics are null. The full zero baseline stays visible.
    For scorer-only exact-pixel diagnostics, pointwise distances have shape
    [3,34,P]. Keep the same covered support and per-patch weighting as the main arm.
    """
    d = np.asarray(distance, dtype=np.float64)
    shape = (3, DISPATCHES, target.patch.size) if pointwise else GRID
    require(d.shape == shape, 'distance shape')
    values = d[..., target.covered] if pointwise else d[..., target.patch[target.covered]]
    require(np.isfinite(values).all(), 'nonfinite distance at a covered patch')
    delta = np.stack([values[i] - values[k] for i, k in HISTORIES])
    a, b = target.pairs.T
    double = delta[:, a] - delta[:, b]
    d_bounds, b_bounds = target.bounds()
    summary = dict(parent=int(target.parent), points=int(target.patch.size), pointwise=pointwise,
                   covered_points=int(target.covered.sum()), missing_points=int((~target.covered).sum()),
                   patches=int(np.unique(target.patch).size),
                   covered_patches=int(np.unique(target.patch[target.covered]).size),
                   missing_patches=int(np.unique(target.patch[~target.covered]).size),
                   delta=_stats(delta, d_bounds, target), double=_stats(double, b_bounds, target))
    if target.pixel_depth is not None:
        at_center = (target.pixel_depth[:, :2] % 12 == 6).all(1)
        summary.update(center_pixels=int(at_center.sum()),
                       center_pixels_covered=int((at_center & target.covered).sum()),
                       noncenter_pixels=int((~at_center).sum()))
    if target.center_active is not None:
        active = target.center_active.all(0) & target.covered
        mixed = target.center_active.any(0) & target.covered & ~active
        summary.update(active_center_points=int(active.sum()),
                       active_center_patches=int(np.unique(target.patch[active]).size),
                       mixed_center_points=int(mixed.sum()),
                       other_center_points=int((target.covered & ~active & ~mixed).sum()))
    return summary
