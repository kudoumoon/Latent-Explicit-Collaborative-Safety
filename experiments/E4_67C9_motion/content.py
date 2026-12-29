"""C9 retrospective content reads at fixed observed-depth addresses.

Use one equally weighted token anchor per frame 0, 4, ..., 48. The 13
anchors come from one bidirectional context. They are available at query
time only. All addresses come from the same preceding observation window.
"""
import numpy as np
import torch


_GRID = (13, 30, 52)
_X = (2*np.arange(52, dtype=np.float64)+1-52)/52
_PERIODS = (slice(0, 5), slice(5, 9), slice(9, 13))
_KEYS = ('global', 'local', 'shift', 'side', 'side_shift', 'side_global')


def _counts(sites):
    if (not isinstance(sites, np.ndarray) or sites.dtype != np.int32
            or sites.shape != _GRID or sites.min() < 0 or sites.max() > 12*12):
        raise ValueError('expected 13 x 30 x 52 native 12x12 pixel counts')
    w = sites.astype(np.float64)
    total = w.sum(axis=(1, 2))
    # Zero support has no estimated mean or direction. Record the missing
    # anchors separately; the temporal read omits them from local averages.
    np.divide(w, total[:, None, None], out=w, where=total[:, None, None] > 0)
    return w, total


def site_info(sites):
    """Six FP64 vectors of length 13. The horizontal moments use image centre.

    overlap is the common fraction of the two normalized weight maps.
    A zero in any moment or overlap is undefined wherever missing is one.
    """
    w, total = _counts(sites)
    return dict(count=total, missing=(total == 0).astype(np.float64),
                center=(w*_X).sum(axis=(1, 2)), second=(w*_X**2).sum(axis=(1, 2)),
                tiles=np.count_nonzero(w, axis=(1, 2)).astype(np.float64),
                overlap=np.minimum(w, np.roll(w, 26, axis=2)).sum(axis=(1, 2)))


def describe_all(tokens, sites):
    """Six FP64 vectors, each in early/middle/late order with 3*C components.

    global and side_global are the full-image mean and signed first moment
    about that mean. local reads the residual at depth-nominated addresses.
    side multiplies those same residuals by the source's signed x coordinate.
    Both shift controls preserve the source signs, weights, support size and
    temporal mask. Only the queried token address moves, by 26 columns.

    Missing anchors are excluded from local, shift, side and side_shift.
    All-missing local periods are zero-coded with the separate site_info mask.
    The two global controls use all anchors, independent of the depth mask.
    """
    w, total = _counts(sites)
    if (not isinstance(tokens, torch.Tensor) or tokens.device.type != 'cpu'
            or tokens.dtype != torch.bfloat16 or tokens.ndim != 4
            or tuple(tokens.shape[:3]) != _GRID or not tokens.shape[3]):
        raise ValueError('expected CPU BF16 [13,30,52,C]')
    channels = tokens.shape[3]
    features = np.zeros((13, len(_KEYS), channels), dtype=np.float64)
    # One FP64 frame at a time keeps the B33 scratch footprint near 25 MiB.
    for t, element in enumerate(tokens.detach()):
        x = element.contiguous().double().numpy().reshape(30*52, channels)
        if not np.isfinite(x).all():
            raise ValueError('nonfinite token content')
        features[t, 0] = x.mean(axis=0)
        x -= features[t, 0]
        signed = w[t]*_X
        weights = np.stack((w[t], np.roll(w[t], 26, axis=1),
                            signed, np.roll(signed, 26, axis=1),
                            np.broadcast_to(_X/(30*52), (30, 52))))
        features[t, 1:] = weights.reshape(5, -1) @ x
        del x
    result = np.zeros((len(_KEYS), len(_PERIODS), channels), dtype=np.float64)
    for j, period in enumerate(_PERIODS):
        frame = features[period]
        result[0, j] = frame[:, 0].mean(axis=0)
        result[-1, j] = frame[:, -1].mean(axis=0)
        valid = total[period] > 0
        if valid.any():
            result[1:-1, j] = frame[valid, 1:-1].mean(axis=0)
    return {key: value.reshape(-1) for key, value in zip(_KEYS, result, strict=True)}


def describe(tokens, sites):
    """Full-image mean, local residual, and equal-mass shifted residual."""
    values = describe_all(tokens, sites)
    return {k: values[k] for k in _KEYS[:3]}


def describe_sides(tokens, sites):
    """Signed horizontal moments of local, shifted, and full-image contents."""
    values = describe_all(tokens, sites)
    return {k: values[k] for k in _KEYS[3:]}
