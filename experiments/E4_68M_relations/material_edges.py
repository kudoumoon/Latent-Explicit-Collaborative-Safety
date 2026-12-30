"""M13. Public candidate correspondences from frame 48 to frames 24 and 36.

Grid cells are 12 x 12 pixels. Each query is the measured centre (6, 6)
of its cell. Each candidate is a historical centre within seven cells in
each direction. A valid edge means two sensor returns only. Neither cell
membership nor visual similarity certifies a shared material point.
"""
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_68F_relations.score import GRID, check
from experiments.E4_68G_relations import align

TIMES = (24, 36)
FRAMES = (*TIMES, 48)
SLOTS = tuple(align.TAPS.index(t) for t in FRAMES)
DIM = 8


class Edges(NamedTuple):
    # Edge axes: history, earlier frame, current centre, historical neighbour.
    geometry: torch.Tensor  # G4 first eight channels, see _geometry
    rgb: torch.Tensor       # absolute centre-colour differences / 255, RGB order
    hy: torch.Tensor        # spatially centred cosines for B9, B21 and H
    shifted: torch.Tensor   # only the historical HY grid rolled by 15 rows
    valid: torch.Tensor     # bool, invalid features are zero padding
    xyz: torch.Tensor       # [history, 2, 1560, 3], historical centres in metres
    xyzn: torch.Tensor      # [history, 1560, 3], current centres in metres
    addr: torch.Tensor      # [1560, 225], row-major historical indices or -1


def _observations(public, n, device):
    """Backproject optical-axis depths in the common decision camera frame."""
    pose = public['pose'][:, FRAMES]
    check(pose.shape == (n, 3, 4, 4) and np.allclose(pose, np.eye(4), atol=1.e-8, rtol=0),
          'stationary camera required')
    z, valid, rgb = (public[key][:, FRAMES] for key in ('z', 'valid', 'rgb'))
    check(z.shape == valid.shape == (n, 3, *GRID) and valid.dtype == bool
          and np.isfinite(z).all() and (z >= 0.).all() and np.array_equal(z > 0., valid),
          'public centre depths')
    check(rgb.shape == (*z.shape, 3) and rgb.dtype == np.uint8, 'public centre colours')
    k = public['k'].astype(np.float64)
    check(k.shape == (n, 3, 3) and np.isfinite(k).all(), 'camera intrinsics')
    y, x = np.divmod(np.arange(align.N), GRID[1])
    pixels = np.stack((12*x+6, 12*y+6, np.ones_like(x)), -1)
    rays = pixels @ np.linalg.inv(k).transpose(0, 2, 1)
    xyz = z.reshape(n, 3, align.N, 1) * rays[:, None]

    def tensor(value, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device=device)

    return (tensor(z).flatten(2), tensor(valid, torch.bool).flatten(2),
            tensor(rgb).flatten(2, 3), tensor(xyz))


def _geometry(now, old, index, spatial):
    """G4 directed features, with current i as source and past j as target.

    Same cell, |dx|/7, |dy|/7, distance/7 (cells), signed and absolute
    log(z_old[j]/z_now[i]) clipped at 2, and absolute same-ray changes
    at i and j in metres clipped at 1. G4 uses the stored zero depth for
    a missing cross-ray. Edge validity is defined only at the two endpoints.
    """
    a, b = now[:, None], old[index]
    log = (b.clamp_min(.001)/a.clamp_min(.001)).log().clamp(-2., 2.)
    change = (now-old).abs().clamp_max(1.)
    fields = (*spatial, log, log.abs(), change[:, None], change[index])
    return torch.stack([v.expand_as(b) for v in fields], -1)


def _appearance(slot):
    layers = slot.reshape(align.N, 3, -1)
    return F.normalize(layers - layers.mean(0, keepdim=True), dim=-1)


@torch.no_grad()
def build(public, tokens):
    """Build FP32 features on the device of the frozen five-slot HY cache.

    At 39 histories the output takes about 1.90 GB. Process one history
    at a time and gather from a single-layer cosine matrix, never from a
    neighbour-expanded HY tensor. No action, identity or label is read.
    """
    check(tokens.ndim == 4 and tokens.shape[1:3] == (len(align.TAPS), align.N)
          and tokens.shape[-1] > 0 and tokens.shape[-1] % 3 == 0
          and tokens.dtype == torch.float32, 'three-layer FP32 HY cache')
    device, n = tokens.device, len(tokens)
    z, valid, rgb, xyz = _observations(public, n, device)
    addr, dx, dy = align.window(device)
    index = addr.clamp_min(0)
    # A roll by half the image height changes only the sampled old HY column.
    shifted = (index - align.N//2) % align.N
    spatial = ((dx.abs()+dy.abs()) == 0, dx.abs()/align.RADIUS, dy.abs()/align.RADIUS,
               (dx*dx+dy*dy).sqrt()/align.RADIUS)
    shape = (n, len(TIMES), align.N, align.K)
    out = Edges(tokens.new_empty((*shape, DIM)), *(tokens.new_empty((*shape, 3)) for _ in range(3)),
                torch.empty(shape, dtype=torch.bool, device=device), xyz[:, :-1], xyz[:, -1], addr)

    for h in range(n):
        now = _appearance(tokens[h, SLOTS[-1]])
        for t, slot in enumerate(SLOTS[:-1]):
            ok = valid[h, -1, :, None] & valid[h, t, index] & (addr >= 0)
            out.valid[h, t] = ok
            out.geometry[h, t] = _geometry(z[h, -1], z[h, t], index, spatial)
            out.rgb[h, t] = (rgb[h, -1, :, None] - rgb[h, t, index]).abs() / 255.
            old = _appearance(tokens[h, slot])
            for layer in range(3):
                cosine = now[:, layer] @ old[:, layer].T
                out.hy[h, t, ..., layer] = cosine.gather(1, index)
                out.shifted[h, t, ..., layer] = cosine.gather(1, shifted)
            for field in (out.geometry, out.rgb, out.hy, out.shifted):
                field[h, t].masked_fill_(~ok[..., None], 0.)
    return out
