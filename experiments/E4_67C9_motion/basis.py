"""Separate the four action coefficients available to the shared summary.

Offline diagnostic only, never replace a candidate's independent input or
prediction with an across-candidate statistic.
"""
import numpy as np

from .design import actions
from wms.safemove import require


def remainder(values, plans):
    """Frobenius residual on all non-stop actions at each individual history."""
    _, gates = actions(plans)
    require(values.shape == gates.shape[:2] and np.isfinite(values).all(), 'scores')
    residuals = []
    for diff, g in zip(values, gates):
        mask = g[:, -1] > 0
        require(mask.sum() == 33 and np.linalg.matrix_rank(g[mask]) == 4, 'motion support')
        q, _ = np.linalg.qr(g[mask], mode='reduced')
        v = diff[mask]
        residuals.append(v-q @ (q.T @ v))
    return np.asarray(residuals)


def stats(values, plans):
    r = remainder(values, plans)
    d = values[np.linalg.norm(plans, axis=2) > 0]
    energy = d @ d
    return dict(max_abs=float(np.max(np.abs(r))), rms=float(np.sqrt(np.mean(r*r))),
                share=float(np.sum(r*r)/energy) if energy > 0 else None)
