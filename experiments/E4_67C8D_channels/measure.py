"""Read-only diagnostics for frozen C4 eight-channel scores."""
import numpy as np
from scipy.special import logsumexp

from experiments.E4_67C2_local.geometry import check
from experiments.E4_67C2_local.run import shift
from experiments.E4_67C8B_sources.measure import agrees


def permutations(active):
    names = {f'roll{k}': np.roll(np.arange(8), k) for k in range(1, 8)}
    names['reverse'] = np.arange(8)[::-1]
    use = np.flatnonzero(active)
    if 1 < len(use) < 8:
        for k in range(1, len(use)+1):
            order = np.arange(8)
            order[use] = np.roll(use, k) if k < len(use) else use[::-1]
            names['active_'+(str(k) if k < len(use) else 'reverse')] = order
    return names


def variants(r, active):
    mean = r.mean(1, keepdims=True)
    fields = dict(original=r, mean=np.broadcast_to(mean, r.shape), residual=r-mean,
                  zero=np.zeros_like(r), spatial=shift(r))
    fields.update({k: r[:, perm] for k, perm in permutations(active).items()})
    return fields


def coverage(d, y):
    mask = d > 0
    q = d[mask.any(-1)].astype(float)
    q /= q.sum(1, keepdims=True)
    positive = (y['labels'][:, None] == 'BLOCK') & (y['count'] > 0)
    return dict(address=mask.any(0).sum(0), action=mask.sum((0, 1)),
                positive=mask[positive].sum(0), gram=q.T @ q)


def footprint(rows):
    result = {k: sum(r[k] for g, r in rows).tolist() for k in ('address', 'action', 'positive')}
    result['histories'] = sum((r['action'] > 0).astype(int) for g, r in rows).tolist()
    result['groups'] = [len({g for g, r in rows if r['action'][j]}) for j in range(8)]
    gram = sum(r['gram'] for g, r in rows)
    result['eigenvalues'] = np.linalg.eigvalsh(gram).tolist()
    result['rank'] = int(np.linalg.matrix_rank(gram))
    return result


def frozen_scores(r, g, d, bias):
    """C4 scoring on every non-STOP query, including the original address set."""
    w = d.sum(2)
    live = w > 0
    check(np.array_equal(live.any(1), np.arange(34) != 1), 'STOP')
    s = np.full(w.shape, -np.inf)
    s[live] = (np.einsum('ajk,jk->aj', d, r+g)[live]/w[live] + np.log(w[live]/320))
    logits = np.full(34, np.nan)
    use = live.any(1)
    logits[use] = bias[use] + np.logaddexp.reduce(s[use], 1) - np.log(live[use].sum(1))
    check(np.isfinite(logits[use]).all(), 'risk logits')
    top = s.argmax(1)
    top[1] = -1
    return logits, top, s


def peaks(x):
    check(x.ndim == 2 and x.shape[1] == 8 and np.isfinite(x).all(), 'channels')
    m = x == x.max(1, keepdims=True)
    return m / m.sum(1, keepdims=True)


def depth_rows(hist, use, fields, group):
    """One vote per address, with a soft target over in-range pixels."""
    h = hist[use].astype(float)
    check((h >= 0).all() and (h.sum(1) > 0).all(), 'counts')
    mass = h[:, :8].sum(1)
    ok = mass > 0
    p = h[ok, :8]/mass[ok, None]
    row = dict(group=group, n=len(h), valid=int(ok.sum()), pixels=h.sum(0).tolist(),
               support=(p > 0).sum(0).tolist(), scores={})
    for name, r in fields.items():
        votes = peaks(r[use][ok])
        matrix = p.T @ votes
        agrees(matrix.sum(), len(p))
        row['scores'][name] = matrix.tolist()
    return row


def depth_table(rows):
    result = {k: sum(r[k] for r in rows) for k in ('n', 'valid')}
    for k in ('pixels', 'support'):
        result[k] = np.sum([r[k] for r in rows], axis=0).tolist()
    check(result['valid'] > 0, 'no measured depth in domain')
    groups = sorted({r['group'] for r in rows if r['valid']})
    result.update(groups=len(groups), methods={})
    for name in rows[0]['scores']:
        by_group = [sum(np.asarray(r['scores'][name]) for r in rows if r['group'] == g)
                    for g in groups]
        matrix = sum(by_group)
        den = matrix.sum(1)
        hits = [float(v/w) if w else None for v, w in zip(matrix.diagonal(), den)]
        result['methods'][name] = dict(
            address=float(np.trace(matrix)/result['valid']),
            group=float(np.mean([np.trace(m)/m.sum() for m in by_group])),
            balanced=float(np.mean([v for v in hits if v is not None])),
            by_bin=hits, matrix=matrix.tolist())
    return result


def change_alignment(old, new, active):
    p, q = old['hist'][:, :8], new['hist'][:, :8]
    valid = (p.sum(1) > 0) & (q.sum(1) > 0)
    check(valid.any(), 'no comparable depths')
    delta = q[valid]/q[valid].sum(1, keepdims=True) - p[valid]/p[valid].sum(1, keepdims=True)
    fields = variants(new['r'] - old['r'], active)
    values = {k: float((r[valid]*delta).sum(1).mean()) for k, r in fields.items()}
    agrees(values['mean'], 0.)
    agrees(values['original'], values['residual'])
    return dict(addresses=len(valid), valid=int(valid.sum()),
                changed=int(np.any(np.abs(delta) > 1e-10, axis=1).sum()), values=values)


def paired(old, new, actions, ref, peaks_ref):
    d = old['d'][actions]
    check(np.array_equal(d, new['d'][actions]) and np.array_equal(old['g'], new['g']),
          'same camera and actions')
    r = new['r'] - old['r']
    mu = r.mean(1)
    w = d.sum(2)
    live = w > 0
    q = np.divide(d, w[..., None], where=live[..., None], out=np.zeros_like(d, dtype=float))
    z = old['source'][actions]
    x = np.einsum('rjk,jk->rj', q, r)
    change = {}
    for name, values in [('neither', np.zeros_like(x)), ('mean', mu[None, :]),
                         ('residual', x-mu), ('original', x)]:
        change[name] = (logsumexp(z+values, axis=1)-logsumexp(z, axis=1)).tolist()
    change['interaction'] = (np.array(change['original']) - change['mean'] - change['residual']
                             + change['neither']).tolist()
    agrees(change['original'], np.subtract(ref['original'][1], ref['original'][0]))
    agrees(z+x, new['source'][actions])
    peak_data = []
    for k, j in enumerate(peaks_ref):
        prior = ref['peaks'][k]
        check(live[:, j].all() and prior['common'] and prior['ties'] == 1, 'peak registration')
        agrees(x[:, j], prior['local'])
        agrees(np.dot(q[0, j]-q[1, j], r[j]-mu[j]), x[0, j]-x[1, j])
        peak_data.append(dict(mean=float(mu[j]), local=x[:, j].tolist(),
                              residual=(x[:, j]-mu[j]).tolist(), q=q[:, j].tolist(),
                              delta=r[j].tolist(), before=old['hist'][j].tolist(),
                              after=new['hist'][j].tolist(), hits=new['hits'][actions[0], j].tolist()))
    return dict(case=ref['case'], change=change, peaks=peak_data)
