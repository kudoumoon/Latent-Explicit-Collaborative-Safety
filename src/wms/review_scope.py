"""Separate physical ambiguity, source selection and paid applicability."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Scope:
    request: str
    tiles: tuple[int, ...]
    admissible: tuple[int, ...]
    passed: tuple[bool, ...]


def physical_scope(request, tiles, low, passed, restrict=True):
    """Candidate order is prior distance from patch centre, then native ID."""
    if (not request or len(tiles) != 9 or len(set(tiles)) != 9 or
            low.shape != (9, 3) or low.dtype.kind not in 'iu' or (low < 0).any()
            or passed.shape != (3,) or passed.dtype.kind != 'b'):
        raise ValueError("unregistered evidence")
    votes = low[:, passed]
    coverage = list(zip((votes > 0).sum(1), votes.sum(1)))
    best = max(coverage)
    eligible = tuple(sorted((i for i, pair in enumerate(coverage) if not restrict or pair == best),
                            key=lambda i: ((i//3-1)**2+(i%3-1)**2, tiles[i])))
    return Scope(request, tuple(map(int, tiles)), eligible, tuple(map(bool, passed)))


def nominate(scope, affinity):
    """Spatial prior resolves ties only. This does not install an obstacle."""
    if affinity.shape != (9,) or not np.isfinite(affinity).all():
        raise ValueError("invalid affinity")
    return max(scope.admissible, key=lambda i: affinity[i])


def authorize_update(scope, request, tile, hits, applicable):
    """Each swept prefix needs its own hit and independently valid physical scope."""
    if (scope.request != request or tile not in [scope.tiles[i] for i in scope.admissible]
            or hits.shape != (3,) or applicable.shape != (3,)
            or hits.dtype.kind != 'b' or applicable.dtype.kind != 'b'):
        raise ValueError("receipt binding")
    return hits & applicable & np.array(scope.passed)

