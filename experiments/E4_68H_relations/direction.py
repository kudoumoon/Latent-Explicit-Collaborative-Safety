"""H1. Signed differences of the G9 synchronous clearances at the same point.

Intervals touching zero carry no direction label. Predictions equal to zero
remain ties. The outer training loop averages complete parents equally. Score
each sealed parent on the same G9 grid, after averaging distances across seeds.
"""
from dataclasses import dataclass

import numpy as np
import torch

from experiments.E4_68F_relations.targets import require
from experiments.E4_68G_relations import shared_points as sp


@dataclass(frozen=True)
class SignGrid:
    sign: torch.Tensor
    weight: torch.Tensor
    sign_n: int
    sign_blocks: int
    sign_actions: int
    sign_histories: int


@dataclass(frozen=True)
class DirectionTarget:
    points: sp._DevicePoints  # G9 interval loss, on the identical covered points
    delta: SignGrid
    double: SignGrid


def _prepare_grid(bounds, covered, patch, device, dtype, name):
    """Cache point weights on CPU. Each nonempty level gets equal sibling mass."""
    lo, hi = (x[..., covered] for x in bounds)
    sign = (lo > 0).astype(np.int8) - (hi < 0).astype(np.int8)
    history, action, point = np.nonzero(sign)
    require(point.size > 0, f'no covered {name} direction in training parent')

    # Count only signed points within each (history pair, action, block).
    h, a, _ = sign.shape
    cell = history * a + action
    block_keys = cell * sp.GRID[-1] + patch[point]
    blocks, index, count = np.unique(block_keys, return_inverse=True, return_counts=True)
    blocks_per_cell = np.bincount(blocks // sp.GRID[-1], minlength=h*a)
    actions_per_history = (blocks_per_cell.reshape(h, a) > 0).sum(1)
    histories = np.count_nonzero(actions_per_history)
    weight = np.zeros_like(sign, dtype=np.float64)
    weight[history, action, point] = 1. / (
        histories * actions_per_history[history] * blocks_per_cell[cell] * count[index])
    require(abs(weight.sum() - 1.) < 1.e-12, 'direction weight normalization')
    return SignGrid(torch.as_tensor(sign, device=device, dtype=dtype),
                    torch.as_tensor(weight, device=device, dtype=dtype),
                    int(point.size), int(blocks.size), int(actions_per_history.sum()), int(histories))


def prepare_direction(target, fold, device, dtype=torch.float32):
    """Only accept a G9 load_train_points record outside the fold being predicted."""
    require(isinstance(target, sp.SharedPoints)
            and isinstance(target.parent, (int, np.integer)) and not isinstance(target.parent, bool)
            and target.parent in sp._fold(fold, True), 'training parent outside allowed split')
    require(target.pixel_depth is None and target.center_active is None, 'scorer-only point fields')
    require(dtype in (torch.float32, torch.float64), 'direction precision')
    # Assign labels from the original float64 endpoints before casting to the training dtype.
    patch = target.patch[target.covered].astype(np.int64)
    grids = [_prepare_grid(bounds, target.covered, patch, device, dtype, name)
             for bounds, name in zip(target.bounds(), ('delta', 'double'), strict=True)]
    return DirectionTarget(target.to(device, dtype), *grids)


def direction_loss(distance, target):
    """Return scalar (delta, double) logistic losses on one whole training triad."""
    require(isinstance(target, DirectionTarget), 'expected a prepared training target')
    points = target.points
    require(tuple(distance.shape) == sp.GRID and distance.dtype == points.weight.dtype
            and distance.device == points.weight.device, 'direction distance grid or precision')
    d = distance[..., points.patch]
    require(torch.isfinite(d).all(), 'nonfinite training point distance')
    delta = torch.stack([d[i] - d[k] for i, k in sp.HISTORIES])
    a, b = points.pairs.unbind(1)
    double = delta[:, a] - delta[:, b]

    def loss(x, grid):
        z = -grid.sign * x / sp.SCALE_M
        return (torch.logaddexp(z, z.new_zeros(())) * grid.weight).sum()

    return loss(delta, target.delta), loss(double, target.double)


def _macro(pred, bounds, target, expected):
    """Independent NumPy reduction by sorted block, then action, then history pair."""
    lo, hi = (x[..., target.covered] for x in bounds)
    positive, negative = lo > 0, hi < 0
    known = positive | negative
    margin = np.where(positive, pred, -pred)
    require((known.sum(), (known & (margin > 0)).sum(), (known & (margin < 0)).sum(),
             (known & (pred == 0)).sum()) ==
            tuple(expected[k] for k in ('sign_n', 'correct', 'wrong', 'ties')),
            'G9 direction disagreement')
    if not known.any():
        return dict(sign_loss=None, macro_correct=None, macro_wrong=None, macro_ties=None,
                    sign_blocks=0, sign_actions=0, sign_histories=0)

    patch = target.patch[target.covered]
    order = np.argsort(patch, kind='stable')
    first = np.flatnonzero(np.r_[True, np.diff(patch[order]) != 0])
    counts = np.add.reduceat(known[..., order], first, axis=-1)
    blocks = (counts > 0).sum(-1)
    actions = (blocks > 0).sum(-1)
    histories = int(np.count_nonzero(actions))

    def average(values):
        totals = np.add.reduceat(np.where(known, values, 0.)[..., order], first, axis=-1)
        cell = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0).sum(-1)
        pair = np.divide(cell, blocks, out=np.zeros_like(cell), where=blocks > 0).sum(-1)
        return float(np.mean(pair[actions > 0] / actions[actions > 0]))

    return dict(sign_loss=average(np.logaddexp(0., -margin / sp.SCALE_M)),
                macro_correct=average(margin > 0), macro_wrong=average(margin < 0),
                macro_ties=average(pred == 0), sign_blocks=int(blocks.sum()),
                sign_actions=int(actions.sum()), sign_histories=histories)


def direction_stats(distance, target, pointwise=False):
    """Extend G9 point_stats in place on its new result. Scoring requires sealed predictions.

    sign_blocks counts supported (history pair, action or action pair, block)
    cells. sign_actions and sign_histories count their nonempty parent groups.
    The original raw direction counts and interval errors remain unchanged.
    """
    result = sp.point_stats(distance, target, pointwise=pointwise)
    d = np.asarray(distance, dtype=np.float64)
    values = d[..., target.covered] if pointwise else d[..., target.patch[target.covered]]
    delta = np.stack([values[i] - values[k] for i, k in sp.HISTORIES])
    a, b = target.pairs.T
    double = delta[:, a] - delta[:, b]
    for name, pred, bounds in zip(('delta', 'double'), (delta, double), target.bounds(), strict=True):
        result[name].update(_macro(pred, bounds, target, result[name]))
    return result
