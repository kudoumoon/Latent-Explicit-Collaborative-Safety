"""M18. Replay M15c on public histories and a frozen training fold.

Use transport_basis.build directly for the M16c geometry prior. Its Bank
already supports arbitrary row batches and reads no colours or labels.
"""
import numpy as np
from scipy.special import expit

from experiments.E4_68F_relations.score import check
from . import fixed_replay, persistent_field, ray_motion


def stable(public, device='cpu'):
    """M15c action, coverage and stable columns, in the original NumPy precision."""
    check(str(device) == 'cpu', 'M15c replay requires CPU')
    check(np.allclose(public['pose'][:, ray_motion.FRAMES], np.eye(4), rtol=0, atol=1.e-8),
          'stationary camera required')
    return fixed_replay.designs(persistent_field.features(public))['stable']


def score_fixed(features, params, k):
    """Predict [history, candidate] with only fold k's M15c stable parameters."""
    weight, mean, scale, keep = (
        params[f'stable_{k}_{key}'] for key in ('weight', 'mean', 'scale', 'keep'))
    d = sum(len(persistent_field.NAMES[key]) for key in ('action', 'coverage', 'stable'))
    check(features.ndim == 3 and features.shape[-1] == d and weight.shape == (d+1,)
          and mean.shape == scale.shape == keep.shape == (d,) and keep.dtype == bool,
          'stable feature or coefficient shape')
    check(all(x.dtype == np.float64 and np.isfinite(x).all()
              for x in (features, weight, mean, scale)) and (scale[keep] > 0).all(),
          'invalid stable features or coefficients')
    # Training-constant columns remain zero even if the new history differs.
    x = np.divide(features-mean, scale, out=np.zeros_like(features), where=keep)
    return expit(x @ weight[1:] + weight[0])
