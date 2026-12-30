"""M5 F3 training-only active-source clearance intervals, in metres.

Each event has three consecutive histories with the same 34 candidate vectors.
The contrasts are h_i - h_j for i < j, then action a - b for equal ALT a < b.
No other history or supervision enters an individual prediction.
"""
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_68F_relations.score import check, equal_alt


SCALE_M = .20
HISTORY_PAIRS = ((0, 1), (0, 2), (1, 2))


class Prepared(NamedTuple):
    """All fields have the event as their first axis."""
    gap: torch.Tensor
    delta: torch.Tensor
    double: torch.Tensor
    pairs: torch.Tensor


def _events(bounds, action):
    bounds, action = np.asarray(bounds), np.asarray(action)
    check(bounds.ndim == 3 and bounds.shape[1:] == (34, 2)
          and len(bounds) > 0 and len(bounds) % 3 == 0, 'expected complete F3 events')
    check(bounds.dtype == np.float64 and np.isfinite(bounds).all()
          and (bounds[..., 0] <= bounds[..., 1]).all(), 'invalid active gap intervals')
    check(action.shape == (len(bounds), 34, 3) and np.isfinite(action).all(),
          'invalid action bank')
    banks = action.reshape(-1, 3, 34, 3)
    check((banks == banks[:, :1]).all(), 'candidate mismatch across histories')
    pairs = [equal_alt(bank) for bank in banks[:, 0]]
    check(all(p.shape == (16, 2) for p in pairs), 'expected 16 equal ALT pairs per event')
    return bounds.reshape(-1, 3, 34, 2), np.stack(pairs)


def prepare(bounds, action, device='cpu'):
    """Build interval differences before training, always using opposite endpoints."""
    gap, pairs = _events(bounds, action)
    delta = np.stack([gap[:, i] - gap[:, j, :, ::-1] for i, j in HISTORY_PAIRS], axis=1)
    a, b = np.moveaxis(pairs, -1, 0)
    double = (np.take_along_axis(delta, a[:, None, :, None], axis=2)
              - np.take_along_axis(delta[..., ::-1], b[:, None, :, None], axis=2))
    return Prepared(*(torch.tensor(x, device=device) for x in (gap, delta, double, pairs)))


def loss(pred_m, prepared):
    """Return equal-event Huber losses [gap, delta, double] in units of 0.20 m."""
    check(pred_m.shape == (len(prepared.gap)*3, 34) and pred_m.is_floating_point()
          and pred_m.device == prepared.gap.device, 'prediction shape, type or device')
    check(torch.isfinite(pred_m).all(), 'nonfinite predicted gap')
    gap = pred_m.double().reshape(-1, 3, 34)
    delta = torch.stack([gap[:, i] - gap[:, j] for i, j in HISTORY_PAIRS], dim=1)
    a, b = prepared.pairs.unbind(-1)
    double = (delta.gather(2, a[:, None].expand(-1, 3, -1))
              - delta.gather(2, b[:, None].expand(-1, 3, -1)))

    def huber(x, interval):
        lo, hi = interval.unbind(-1)
        error = torch.maximum(lo-x, x-hi).clamp_min(0.) / SCALE_M
        terms = F.smooth_l1_loss(error, torch.zeros_like(error), beta=1., reduction='none')
        return terms.mean((1, 2)).mean()

    return torch.stack((huber(gap, prepared.gap), huber(delta, prepared.delta),
                        huber(double, prepared.double))).to(pred_m.dtype)


def _summary(rows):
    x, lo, hi = (np.concatenate(v) for v in zip(*rows))
    error = np.abs(x - np.clip(x, lo, hi))
    sign = (lo > 0) | (hi < 0)
    correct = ((lo > 0) & (x > 0)) | ((hi < 0) & (x < 0))
    ties = sign & (x == 0)
    return dict(n=int(x.size), covered=int((error == 0).sum()),
                sign_n=int(sign.sum()), ambiguous=int((~sign).sum()),
                correct=int(correct.sum()), wrong=int((sign & ~correct & ~ties).sum()),
                ties=int(ties.sum()), pred_zero=int((x == 0).sum()),
                mae_m=float(error.mean()), zero_mae_m=float(np.abs(np.clip(0., lo, hi)).mean()))


def stats(pred_m, bounds, action):
    """Independent NumPy scoring, including ambiguous intervals in both MAEs.

    covered counts predictions inside closed intervals. Strict sign compares
    with zero, separate from the physical classification tolerance. ties counts
    zero predictions on sign-identifiable rows and pred_zero counts all zeros.
    """
    gaps, pairs = _events(bounds, action)
    pred = np.asarray(pred_m, dtype=np.float64)
    check(pred.shape == (len(gaps)*3, 34) and np.isfinite(pred).all(), 'invalid predicted gaps')
    rows = dict(gap=[], delta=[], double=[])
    for x, interval, pair in zip(pred.reshape(-1, 3, 34), gaps, pairs, strict=True):
        lo, hi = interval[..., 0], interval[..., 1]
        rows['gap'].append((x.ravel(), lo.ravel(), hi.ravel()))
        a, b = pair.T
        for i, j in HISTORY_PAIRS:
            d, left, right = x[i]-x[j], lo[i]-hi[j], hi[i]-lo[j]
            rows['delta'].append((d, left, right))
            rows['double'].append((d[a]-d[b], left[a]-right[b], right[a]-left[b]))
    return {key: _summary(entries) for key, entries in rows.items()}
