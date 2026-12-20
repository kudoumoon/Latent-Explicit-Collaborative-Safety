"""Linear decomposition of E4.30's unchanged peak-window score."""
from dataclasses import dataclass

import numpy as np

from experiments.E4_29_increment.run import check, digest

EPS = 1e-12
PARTS = ('rgb', 'time', 'column', 'coarse', 'R')
SHIFTS = ('forward', 'inverse', 'local_forward', 'local_inverse')
FRAMES = ('frame7', 'frame8', 'frame9')
TERMS = ('p', *PARTS, 'S', 'no_column', 'band', *SHIFTS, 'shift_mean', 'local_mean', 'H', 'J', *FRAMES)


def grouped_mean(x, group):
    """Broadcast each nonempty group's channel means back to its actual pixels."""
    count = np.bincount(group)
    used = count > 0
    means = np.zeros((len(count), 3))
    for c in range(3):
        means[used, c] = np.bincount(group, weights=x[:, c])[used] / count[used]
    return means[group]


def roll_sources(group, numerator, denominator):
    """Gather indices for positive cyclic shifts, in stable within-group order."""
    order = np.argsort(group, kind='stable')
    count = np.bincount(group)
    size = count[group[order]]
    start = (count.cumsum() - count)[group[order]]
    shift = np.maximum(1, size * numerator // denominator)
    source = np.empty_like(order)
    source[order] = order[start + (np.arange(len(order)) - start - shift) % size]
    return source


def geometry(mask):
    check(mask.ndim == 3 and mask.shape[0] == 3 and mask.dtype == np.bool_
          and mask.any(axis=(1, 2)).all(), 'template support')
    frame, y, x = np.nonzero(mask)
    _, height, width = mask.shape
    row, column = frame * height + y, frame * width + x
    band = column * ((height + 59) // 60) + y // 60
    return frame, row, column, band


def permutations(mask):
    frame, row, column, band = geometry(mask)
    horizontal = roll_sources(row, 3, 8)
    vertical = roll_sources(column, 2, 5)
    joint = horizontal[vertical]
    local = roll_sources(band, 2, 5)
    result = {}
    for name, reverse, p in (('forward', 'inverse', joint),
                             ('local_forward', 'local_inverse', local)):
        inverse = np.argsort(p)
        check(np.array_equal(p[inverse], np.arange(len(p)))
              and np.array_equal(frame[p], frame), 'permutation support')
        result[name], result[reverse] = p, inverse
    check(np.array_equal(band[local], band), 'stratum changed')
    return result


def residual(mask, t):
    return t - grouped_mean(t, geometry(mask)[3])


def check_closure(values):
    check(set(values) == set(TERMS) and np.isfinite(list(values.values())).all(), 'term census')
    p = values['p']
    errors = (p - sum(values[k] for k in PARTS), p - sum(values[k] for k in FRAMES),
              p - values['S'] - values['rgb'] - values['time'],
              p - values['band'] - values['R'],
              values['no_column'] - values['coarse'] - values['R'],
              p - values['H'] - values['shift_mean'], p - values['J'] - values['local_mean'],
              values['shift_mean'] - (values['forward'] + values['inverse']) / 2,
              values['local_mean'] - (values['local_forward'] + values['local_inverse']) / 2)
    check(max(map(abs, errors)) <= EPS, 'projection closure')


@dataclass
class Template:
    mask: np.ndarray
    off: np.ndarray
    on: np.ndarray
    vectors: np.ndarray
    metadata: dict

    @classmethod
    def build(cls, mask, off, on):
        frame, _, column, band = geometry(mask)
        check(off.shape == on.shape == (int(mask.sum()), 3)
              and off.dtype == on.dtype == np.float64 and (off != on).any(axis=1).all(),
              'reference pixels')
        t = on - off
        pooled = np.broadcast_to(t.mean(axis=0), t.shape)
        by_frame, by_column, by_band = (grouped_mean(t, g) for g in (frame, column, band))
        parts = [pooled, by_frame - pooled, by_column - by_frame, by_band - by_column,
                 t - by_band]
        gram = np.stack([z.ravel() for z in parts])
        gram = gram @ gram.T / t.size
        check(np.max(np.abs(gram - np.diag(np.diag(gram)))) <= EPS, 'nonorthogonal terms')
        energies = {k: float(gram[i, i]) for i, k in enumerate(PARTS)}
        energy = float(np.mean(t ** 2))
        check(energy > 0 and abs(energy - sum(energies.values())) <= EPS, 'reference energy')
        shifted, alignment = {}, {}
        for name, index in permutations(mask).items():
            z = t[index]
            shifted[name] = z
            energy_change = float(np.mean(z ** 2) - energy)
            group = band if name.startswith('local_') else frame
            delta = grouped_mean(z, group) - (by_band if group is band else by_frame)
            check(abs(energy_change) <= EPS and np.max(np.abs(delta)) <= EPS, 'shift invariants')
            alignment[name] = dict(fixed=int((index == np.arange(len(index))).sum()),
                                   energy_change=energy_change,
                                   mean_change=float(np.abs(delta).max()),
                                   autocorrelation=float(np.mean(t * z) / energy),
                                   index_sha256=digest(index.astype('<i8', copy=False)))
        shifted_mean = (shifted['forward'] + shifted['inverse']) / 2
        local_mean = (shifted['local_forward'] + shifted['local_inverse']) / 2
        h, j = t - shifted_mean, t - local_mean
        check(np.max(abs(grouped_mean(j, band))) <= EPS, 'coarse color not canceled')
        matrices = [t, *parts, t - by_frame, t - by_column, by_band,
                    *(shifted[k] for k in SHIFTS), shifted_mean, local_mean, h, j,
                    *(t * (frame == i)[:, None] for i in range(3))]
        vectors = np.stack([m.ravel() for m in matrices])
        meta = dict(N=t.size, pixels=np.bincount(frame).tolist(), energy=energy,
                    energy_by_term=energies, mask_sha256=digest(mask), shifts=alignment)
        return cls(mask, off, on, vectors, meta)

    def measure(self, peak):
        check(peak.shape == (*self.mask.shape, 3), 'peak dimensions')
        x = peak[self.mask].astype(float)
        check(0 <= x.min() <= x.max() <= 1, 'invalid RGB')
        errors = [float(np.mean((x - z) ** 2)) for z in (self.off, self.on)]
        p = errors[0] - errors[1]
        numerator = 2 * (self.vectors @ (x - (self.off + self.on) / 2).ravel())
        terms = dict(zip(TERMS, (numerator / x.size).tolist(), strict=True))
        check(abs(terms['p'] - p) <= EPS, 'MSE linearity')
        # Keep legacy subtraction and exact-sign convention, including ties.
        terms['p'] = p
        check_closure(terms)
        return dict(N=x.size, terms=terms, numerator=dict(zip(TERMS, numerator.tolist(), strict=True)))


class ResidualBank:
    """Use each target's own support even where the source's mask has a hole."""

    def __init__(self, specs):
        union = np.logical_or.reduce([mask for mask, _ in specs])
        self.mask = union
        self.n = np.array([r.size for _, r in specs])
        self.rows = np.zeros((len(specs), int(union.sum()), 3))
        for row, (mask, r) in zip(self.rows, specs, strict=True):
            check(r.shape == (int(mask.sum()), 3), 'residual shape')
            row[mask[union]] = r
        self.rows = self.rows.reshape(len(specs), -1)

    def numerators(self, peak):
        check(peak.shape == (*self.mask.shape, 3), 'projection dimensions')
        # The midpoint cancels in every contrast so no source midpoint is subtracted.
        return 2 * (self.rows @ peak[self.mask].astype(float).ravel())
