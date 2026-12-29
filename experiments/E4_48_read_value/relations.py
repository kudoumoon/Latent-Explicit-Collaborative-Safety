"""E4.48 native-only feature kernel. No I/O and no access to outcomes.

Only geometry, raw native activations and the zero-strength attention probes
enter this file. The returned vector is intentionally independent of row keys.
"""
import numpy as np

from experiments.E4_29_increment.run import check
from experiments.E4_38_reread.routes import CELL

BASE = ("right", "targets", "links", "sources", "time_two")
A1 = BASE + ("z_current", "z_noise")
A2 = A1 + ("mass", "rounded_rms")
MODELS = {"A0": BASE, "A1": A1, "A2": A2, "A3": A2 + ("z_clean",),
          "M": A2 + ("hidden",), "only": ("hidden",), "no_write": A2 + ("z_query",),
          "no_query": A2 + ("h_noise",), "misaligned": A2 + ("wrong",),
          "position": A2 + ("position",)}
COLUMNS = tuple(dict.fromkeys(column for columns in MODELS.values() for column in columns))


def centered(x):
    """Off-diagonal U-centering of a linear Gram matrix. Data are [row, channel]."""
    x = np.asarray(x, dtype=np.float64)
    check(x.ndim == 2 and len(x) >= 4 and x.shape[1] > 0 and np.isfinite(x).all(),
          "finite matrix and at least four rows required")
    n = len(x)
    gram = x @ x.T
    np.fill_diagonal(gram, 0.)
    r = gram.sum(1)
    gram -= (r[:, None] + r[None, :]) / (n-2)
    gram += r.sum() / ((n-1)*(n-2))
    np.fill_diagonal(gram, 0.)
    norm = np.linalg.norm(gram)
    check(np.isfinite(norm) and norm > 0, "zero or invalid centered norm")
    return gram/norm


def alpha(a, b):
    check(a.shape == b.shape, "unpaired Gram matrices")
    value = float(np.einsum("ij,ij->", a, b))
    check(np.isfinite(value) and abs(value) <= 1+1e-12, "invalid alignment")
    return value


def addresses(pairs):
    """Use only indexed addresses. The target belongs to the commanded peak slice."""
    q = np.asarray([i for i, _ in pairs])
    check(q.dtype.kind in "iu" and len(q) >= 4 and np.all(q[1:] > q[:-1]) and
          np.all((CELL <= q) & (q < 2*CELL)), "query addresses")
    lengths = np.asarray([len(v) for _, v in pairs])
    check(np.all(lengths > 0) and all(list(v) == sorted(set(v)) for _, v in pairs),
          "empty or duplicate address")
    src = np.asarray([j for _, v in pairs for j in v])
    check(src.dtype.kind in "iu" and np.all((src >= 0) & (src < 4*CELL)), "source bounds")
    check(np.ptp(src % 52 // 26) == 0, "translation proof requires one half-screen")
    shifted = src//52*52+(src+26) % 52
    return q, src, shifted, lengths


def source_gram(x, src, lengths):
    """Mean within each supported target's own set, not across targets."""
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    reduced = np.add.reduceat(np.asarray(x[src], dtype=np.float64), starts, axis=0)
    return centered(reduced/lengths[:, None])


def coordinates(pairs):
    q, src, shifted, counts = addresses(pairs)
    index = np.arange(4*CELL)
    coords = np.column_stack((index//CELL / 3., index % CELL//52 / 29., index % 52 / 51.))
    target = centered(coords[q, 1:])
    right = alpha(source_gram(coords, src, counts), target)
    wrong = alpha(source_gram(coords, shifted, counts), target)
    check(abs(right-wrong) <= 1e-12, "half-screen translation identity")
    return right, abs(right-wrong)


def features(side, pairs, probe, history, query, z, current, noise, velocity):
    """All inputs are [token, channel] with row-major time/height/width tokens."""
    check(side in ("left", "right"), "command")
    check(set(probe) == ({"targets", "mass", "rounded_rms"} if pairs else {"targets"})
          and probe["targets"] == len(pairs), "native probe schema")
    if not pairs:
        # A structural identity. No pseudo-value is sent to a fitted model.
        return None
    q, src, shifted, counts = addresses(pairs)
    check(history.shape == query.shape and history.shape[0] == 4*CELL and
          z.shape == noise.shape == velocity.shape and z.shape[0] == 4*CELL and
          current.shape == (CELL, z.shape[1]), "token shapes")
    pos, deviation = coordinates(pairs)
    hidden = [source_gram(history, v, counts) for v in (src, shifted)]
    code = [source_gram(z, v, counts) for v in (src, shifted)]
    native = centered(query[q])
    eps = centered(noise[q])
    estimated = centered(noise[q].astype(np.float64)-velocity[q].astype(np.float64))
    cur = centered(current[q % CELL])

    def difference(source, target):
        return alpha(source[0], target)-alpha(source[1], target)

    row = dict(right=int(side == "right"), targets=len(q), links=len(src),
               sources=len(np.unique(src)), time_two=int(np.any(src//CELL == 2)),
               z_current=difference(code, cur), z_noise=difference(code, eps),
               mass=probe["mass"], rounded_rms=probe["rounded_rms"],
               z_clean=difference(code, estimated), hidden=difference(hidden, native),
               z_query=difference(code, native), h_noise=difference(hidden, eps),
               wrong=alpha(hidden[1], native), position=pos)
    check(set(row) == set(COLUMNS) and np.isfinite(list(row.values())).all() and
          0 <= row["mass"] <= 1+1e-6 and row["rounded_rms"] >= 0, "invalid feature")
    return row, deviation
