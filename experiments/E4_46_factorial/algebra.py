"""E4.46 D01a. Balanced Walsh contrasts of RGB. No model or data loading."""
from itertools import combinations, product
from math import prod

import numpy as np

from experiments.E4_29_increment.run import SIDES, WORLDS, bits, check

EPS = 1e-12
CHANNELS = 16 * 480 * 832 * 3
ARMS = ('natural', 'roundtrip', 'current')
NATURAL = tuple(product(WORLDS, SIDES, (0, 1)))
CONTROL = tuple(product(WORLDS, SIDES, (None,)))
REFERENCES = tuple(product(SIDES, (0, 1)))
CELLS = dict(natural=NATURAL, roundtrip=CONTROL, current=CONTROL, reference=CONTROL)
INDEX = dict(natural=list(range(16)), roundtrip=list(range(16, 24)), current=[28] * 8,
             reference=[24 + REFERENCES.index((s, bits(w, s))) for w, s, _ in CONTROL])
RAW_ORDER = [['natural', *r] for r in NATURAL] + [['roundtrip', *r] for r in CONTROL] + [
    ['reference', *r] for r in REFERENCES] + [['current']]


def close(a, b, name):
    check(np.all(np.abs(np.asarray(a) - b) <= EPS), name)


def subsets(factors):
    return tuple(''.join(c) for k in range(len(factors) + 1) for c in combinations(factors, k))


TERMS = subsets('ALRN')
CONDITIONAL = subsets('BCN')


def signs(cell):
    w, s, n = cell
    return dict(A=-1 if s == 'left' else 1,
                L=2 * bits(w, 'left') - 1, R=2 * bits(w, 'right') - 1,
                N=0 if n is None else 2 * n - 1,
                B=2 * bits(w, s) - 1, C=2 * bits(w, SIDES[1 - SIDES.index(s)]) - 1)


def walsh(cells, names):
    # Eight actual observations for each control. N interactions are identically zero.
    h = np.array([[prod(signs(cell)[k] for k in term) for term in names]
                  for cell in cells], dtype=np.float64)
    check(np.array_equal(h @ h.T, len(cells) * np.eye(len(cells))), 'unbalanced design')
    return h


def coefficients(arm, raw):
    rows = raw[INDEX[arm]]
    h = walsh(CELLS[arm], TERMS)
    coef = h.T @ rows / len(rows)
    check(np.array_equal(h @ coef, rows), 'full design inverse')
    return dict(zip(TERMS, coef, strict=True))


def basis():
    """29 independent rows. Compress T to its four free coefficients, retain all RGB axes."""
    identity = np.eye(29)
    names = dict(natural=TERMS, roundtrip=subsets('ALR'), reference=('', 'A', 'L', 'R'),
                 current=('',))
    order = [[arm, term] for arm, terms in names.items() for term in terms]
    raw = {arm: coefficients(arm, identity) for arm in names}
    forward = np.stack([raw[arm][term] for arm, term in order])
    # Reconstruct each of the four references from T[0], T[A], T[L], T[R].
    # For action -1 the effective L weight is twice L, and conversely for R.
    inverse = np.zeros_like(identity)
    inverse[:16, :16] = walsh(NATURAL, TERMS)
    inverse[16:24, 16:24] = walsh(CONTROL, subsets('ALR'))
    for j, (side, bit) in enumerate(REFERENCES):
        inverse[24 + j, 24:26] = [1, -1 if side == 'left' else 1]
        inverse[24 + j, 26 + SIDES.index(side)] = 2 * (2 * bit - 1)
    inverse[28, 28] = 1
    check(np.array_equal(inverse @ forward, identity), 'RGB basis inverse')
    coef = {arm: coefficients(arm, inverse) for arm in names}
    t = coef['reference']
    check(all(not t[k].any() for k in set(TERMS) - {'', 'A', 'L', 'R', 'AL', 'AR'})
          and np.array_equal(t['AL'], -t['L']) and np.array_equal(t['AR'], t['R']),
          'reference support')
    return order, forward, inverse, coef


COEF_ORDER, FORWARD, INVERSE, COEF = basis()


def pixel_block(x):
    """Use direct coefficient sums of products to avoid subtracting large RGB energies."""
    check(x.ndim == 2 and x.shape[0] == 29 and x.shape[1] > 0
          and x.dtype == np.float64 and 0 <= x.min() <= x.max() <= 1, 'FP64 RGB block')
    y = FORWARD @ x
    error = np.abs(INVERSE @ y - x).max(axis=1)
    check(np.all(error <= EPS), 'RGB inverse drift')
    return x @ x.T, y @ y.T, error


def validate_grams(rgb, gram, channels):
    for a in (rgb, gram):
        check(a.dtype == np.float64 and a.shape == (29, 29) and channels > 0
              and np.isfinite(a).all() and np.all(a.diagonal() >= 0), 'invalid Gram')
        close((a - a.T) / channels, 0, 'Gram symmetry')
        check(np.linalg.eigvalsh(a / channels).min() >= -EPS, 'Gram PSD')
    close((FORWARD @ rgb @ FORWARD.T - gram) / channels, 0, 'coefficient Gram')
    close((INVERSE @ gram @ INVERSE.T - rgb) / channels, 0, 'inverse Gram')


def raw_errors(rgb, channels, arm):
    idx = INDEX[arm]
    targets = [24 + REFERENCES.index((s, bits(w, s))) for w, s, _ in CELLS[arm]]
    return (rgb[idx, idx] + rgb[targets, targets] - 2 * rgb[idx, targets]) / channels


def ratio(a, b):
    return a / b if b > 0 else None


def measure(gram, channels, y, t):
    """One or more terms. Denominator is always the number of future RGB channels."""
    def dot(a, b):
        return float(np.sum((a @ gram) * b))

    yy, tt, yt = dot(y, y), dot(t, t), dot(y, t)
    sse = dot(y - t, y - t)
    gain = 2 * yt - yy
    close((tt - sse - gain) / channels, 0, 'error identity')
    check(min(yy, tt, sse) / channels >= -EPS, 'negative energy')
    # Scaling by any amount has no effect on a zero vector. An absent
    # target makes relative scores undefined even for an all-zero prediction.
    explain = max(yt, 0.) ** 2 / yy if yy > 0 else 0.
    check(gain <= explain + EPS * channels and explain <= tt + EPS * channels,
          'nonnegative projection bound')
    return dict(output_ss=yy, target_ss=tt, product=yt, sse=sse, gain_sum=gain,
                output=yy / channels, target=tt / channels, dot=yt / channels,
                error=sse / channels, gain=gain / channels, score=ratio(gain, tt),
                projection=ratio(yt, tt), best_nonnegative_scale=ratio(max(yt, 0.), yy),
                explainable_ss=explain, upper=ratio(explain, tt))


def directions(gram, channels):
    t = COEF['reference']
    target = np.stack([t['AL'], t['AR']])
    y = COEF['natural']
    fixed = np.stack([-y['L'], y['R']])
    candidates = {arm: np.stack([COEF[arm][k] for k in ('AL', 'AR')]) for arm in ARMS}
    candidates.update(fixed=fixed, reverse=-fixed, swap=np.stack([-y['R'], y['L']]))
    records = {}
    for name, u in candidates.items():
        joint = measure(gram, channels, u, target)
        sides = [measure(gram, channels, a, b) for a, b in zip(u, target, strict=True)]
        for k in ('target', 'output', 'dot', 'error', 'gain'):
            close(joint[k], sum(r[k] for r in sides), 'paired ' + k)
        records[name] = dict(joint=joint, left=sides[0], right=sides[1])
    first = measure(gram, channels, np.stack([y['L'], y['R']]), np.stack([t['L'], t['R']]))
    row = records['fixed']
    joint = row['joint']
    check(first == joint, 'first-order sign equivalence')
    explained = sum(row[k]['explainable_ss'] for k in SIDES)
    check(joint['explainable_ss'] <= explained + EPS * channels
          and explained <= joint['target_ss'] + EPS * channels, 'separate-scale bound')
    return dict(arms=records, first_order=first, separate_explainable_ss=explained,
                separate_upper=ratio(explained, joint['target_ss']))


def conditional(gram, channels, arm, mse):
    """Resolve B, C, N separately for each command. Check averaging in the raw cell basis."""
    tables = {}
    for side in SIDES:
        indices = [j for j, (_, s, _) in enumerate(CELLS[arm]) if s == side]
        cells = [CELLS[arm][j] for j in indices]
        y = INVERSE[INDEX[arm]][indices]
        t = INVERSE[[24 + REFERENCES.index((side, bits(w, side))) for w, _, _ in cells]]
        h = walsh(cells, CONDITIONAL)
        u, v = h.T @ y / len(y), h.T @ t / len(t)
        check(np.array_equal(h @ u, y) and np.array_equal(h @ v, t), 'conditional inverse')
        check(all(not row.any() for k, row in zip(CONDITIONAL, v, strict=True)
                  if 'C' in k or 'N' in k), 'conditional reference')
        terms = {k: measure(gram, channels, a, b)
                 for k, a, b in zip(CONDITIONAL, u, v, strict=True)}
        for drop in ('C', 'N', 'CN'):
            # Match directly by the remaining inputs, independently of the coefficient filter.
            groups = [tuple(signs(c)[k] for k in 'BCN' if k not in drop) for c in cells]
            avg = np.stack([y[[g == key for g in groups]].mean(0) for key in groups])
            keep = [not set(k).intersection(drop) for k in CONDITIONAL]
            check(np.array_equal(h[:, keep] @ u[keep], avg), 'averaging projection ' + drop)
            measured = measure(gram, channels, avg, t)['error'] / len(y)
            close(measured, sum(terms[k]['error'] for k, take in zip(CONDITIONAL, keep, strict=True)
                                if take), 'projection error')
        tables[side] = terms
    errors = {k: sum(table[k]['error'] for table in tables.values()) / 2 for k in CONDITIONAL}
    close(sum(errors.values()), mse, 'conditional MSE')
    removed = dict(C=sum(v for k, v in errors.items() if 'C' in k),
                   N=sum(v for k, v in errors.items() if 'N' in k),
                   intersection=sum(v for k, v in errors.items() if 'C' in k and 'N' in k),
                   union=sum(v for k, v in errors.items() if 'C' in k or 'N' in k))
    after = {drop: sum(v for k, v in errors.items() if not set(k).intersection(drop))
             for drop in ('C', 'N', 'CN')}
    close(removed['C'] + removed['N'] - removed['intersection'], removed['union'], 'C/N union')
    for drop, group in (('C', 'C'), ('N', 'N'), ('CN', 'union')):
        close(after[drop] + removed[group], mse, 'projection partition')
    diff = after['N'] - after['C']
    return dict(terms=tables, removed=removed, fractions={k: ratio(v, mse) for k, v in removed.items()},
                after=after, delta_mse=diff, d=ratio(diff, mse))


def decompose(rgb, gram, channels=CHANNELS):
    validate_grams(rgb, gram, channels)
    result = {}
    t = COEF['reference']
    for arm in (*ARMS, 'reference'):
        terms = {k: measure(gram, channels, COEF[arm][k], t[k]) for k in TERMS}
        mse = sum(v['error'] for v in terms.values())
        clip_mse = raw_errors(rgb, channels, arm)
        close(mse, clip_mse.mean(), 'Parseval ' + arm)
        result[arm] = dict(observations=len(clip_mse), mse=mse, clip_mse=clip_mse.tolist(),
                           terms=terms, conditional=conditional(gram, channels, arm, mse))
    return dict(channels=channels, arms=result, directions=directions(gram, channels))
