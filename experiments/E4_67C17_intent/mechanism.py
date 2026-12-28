"""Research inference for a single registered horizontal Movement (C4/C5).

No simulator state, sibling observation, labels, future action, V3 mutation or
authorization to move. Raw DiT features live only as long as the caller needs.
"""
from dataclasses import dataclass
import io
from pathlib import Path

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked
from experiments.E4_67C16_value import controlled as d
from . import feedback as fb, stale

RECEIPTS = dict(A='5b1982268330b0e88b4d972a4fff97b07d10f59821f98707faf641517c128e18', C=stale.C,
                D='0388e9c4582af4e793f9e0988486fd3bfe2e517900d4eee00e8464d38e4891c5')


@dataclass(frozen=True)
class Reader:
    profile: str
    weights: tuple
    fold: int | None = None

    @classmethod
    def load(cls, folder, profile, fold=None):
        require(profile in RECEIPTS and (fold in range(6) if profile == 'A' else fold is None),
                'C5 requires the excluded family, C4 profiles do not')
        folder = Path(folder)
        stamp = check(folder, RECEIPTS[profile])
        prefix = f'H_{fold}_' if profile == 'A' else 'H_'
        keys = ('risk', 'tile') if profile == 'C' else (0, 1)
        with np.load(io.BytesIO(_checked(folder/'weights.npz', stamp['weights'])),
                     allow_pickle=False) as data:
            states = tuple(tuple(data[f'{prefix}{key}_{i}'] for i in range(3)) for key in keys)
        return cls(profile, states, fold)


@dataclass(frozen=True)
class Lead:
    movement: tuple
    risk: float
    alert: bool
    old_frame: int
    anchor: int
    evidence_frame: int
    tile: int
    ranking: tuple
    conflict: bool
    retain: bool
    request: bool
    requires_new_observation: bool
    maintenance_candidate: int | None
    maintenance_request: bool


def movement(axis, vector):
    axis, vector = np.asarray(axis, float), np.asarray(vector, float)
    require(axis.shape == vector.shape == (2,) and np.isfinite(axis).all()
            and abs(np.linalg.norm(axis)-1.) < 1e-8, 'registered planar axis')
    good = np.flatnonzero([np.allclose(vector, axis*l, rtol=0., atol=1e-8) for l in fb.LENGTH])
    require(good.size == 1, 'unregistered Movement')
    return int(good[0])


def local_contrast(h, weights, ids, matched):
    """Grid is registered to the explicit camera. H is [4,30,52,2048], in slot order."""
    require(h.shape == (4, 30, 52, 2048) and weights.shape == (6, 6)
            and ids.shape == (9,) and np.array_equal(ids, d.slate(ids[4]))
            and (weights >= 0).all() and (weights <= 1).all() and weights.any(),
            'template registration')
    y, x = divmod(int(ids[0]), 26)
    z = h[1:3, 2*y:2*y+6, 2*x:2*x+6]
    return d.template(weights, z if matched else z[[0, 0]])


def maintain(coarse, scores, ids):
    """Fixed directional reference extent. Never the length used for a verdict."""
    require(coarse.shape == scores.shape == ids.shape == (9,) and np.isfinite(scores).all()
            and np.isfinite(coarse).all() and (coarse >= 0).all(), 'refresh priority')
    return int(np.lexsort((ids, d.DX**2+d.DY**2, -scores, -coarse))[0])


def ask(reader, vector, *, axis, base, ids, old_count, old_gap, contrast,
        matched, coarse=None, reference=None):
    """Return independent warning, source, and an experimental retention suggestion.

    old_count/old_gap/coarse end at this user's length. reference is a separate
    count map of the fixed historical search envelope. No longer score is read.
    """
    j = movement(axis, vector)
    require(reader.profile in RECEIPTS and matched == (reader.profile != 'D')
            and ids.shape == contrast.shape == (9,) and np.issubdtype(ids.dtype, np.integer)
            and np.array_equal(ids, d.slate(ids[4])) and base in d.OUTCOMES
            and old_count.shape == old_gap.shape == (9, j+1)
            and np.isfinite(old_count).all() and (old_count >= 0).all()
            and np.isfinite(old_gap).all() and np.isfinite(contrast).all()
            and np.array_equal(old_count > 0, old_gap < -d.EPS)
            and (np.diff(old_count, axis=-1) >= 0).all(), 'single query contract')
    if matched:
        require(coarse is not None and reference is not None and coarse.shape == old_count.shape,
                'missing registered support')
        x = fb.features(old_gap, old_count, coarse, contrast)
        alternative = int(ids[maintain(reference, contrast, ids)])
    else:
        require(coarse is None and reference is None, 'unobserved area cannot be refreshed')
        lengths = np.broadcast_to(fb.LENGTH[:j+1], old_gap.shape)
        mass = old_count.sum(-2)
        z = np.broadcast_to(contrast[:, None], old_gap.shape)
        x = (np.stack([lengths[0], mass > 0, np.log1p(mass), old_gap.min(-2),
                       z[4], z.max(-2), z.min(-2)], -1),
             np.stack([lengths, old_count > 0, np.log1p(old_count), old_gap,
                       z, z*(old_count > 0)], -1))
        alternative = None
    risk, scores = fb.read(reader.weights, x)
    score = float(risk[j])
    order = tuple(map(int, ids[np.argsort(-scores[:, j], kind='stable')]))
    require(np.isfinite(score) and np.isfinite(scores).all(), 'invalid model response')
    old = bool(old_count[:, j].any())
    alert = score >= .5
    retain = alert or old
    shift = matched and alternative != int(ids[4])
    return Lead(tuple(map(float, vector)), score, alert, 4, int(ids[4]), 8 if matched else 4,
                order[0], order, old and base == 'PASS', retain, base == 'PASS' and retain,
                not matched, alternative, matched and base == 'PASS' and (retain or shift))
