"""C5 offline contrasts on sealed predictions. No policy decisions or fitting.

The post comparison is conditional on the center missing on BOTH requests.
Static uses the initial risk and the best remaining address on that same subset.
Unlike the V3 replay, these hypothetical queries include initially rejected actions.
"""
import csv

import numpy as np

from experiments.E4_67C11_value.intake import digest
from wms.safemove import require


SHAPE = (168, 2, 3)
METRES = (.4, .6, .8)
EVENTS = ('static', 'remove0', 'remove1', 'color0', 'color1', 'move0', 'move1')
CENTER = 4


def pairs(danger):
    """C17/C26 ordering. Always return (penetration, free or contact)."""
    side, event = [], []
    for i, j in np.argwhere(danger[:, 0] != danger[:, 1]):
        s = int(danger[i, 1, j])
        side.append(((i, s, j), (i, 1-s, j)))
    anchor = np.arange(len(danger))//7*7
    for i, s, j in np.argwhere(danger != danger[anchor]):
        a, b = (i, s, j), (anchor[i], s, j)
        require(danger[i, 1-s, j] == danger[anchor[i], 1-s, j], 'changed control side')
        event.append((a, b) if danger[a] else (b, a))
    return dict(side=side, event=event)


def validate(ids, counts, truth):
    require(ids.shape == (168, 2, 9) and ids.dtype.kind in 'iu'
            and ((ids >= 0) & (ids < 390)).all()
            and all(len(np.unique(x)) == 18 for x in ids)
            and np.array_equal(ids, ids[np.arange(168)//7*7]), 'C5 address identity')
    require(truth.shape in ((168, 6), SHAPE)
            and np.isin(truth, ('PENETRATION', 'FREE', 'CONTACT')).all(), 'C5 labels')
    truth = truth.reshape(SHAPE)
    danger = truth == 'PENETRATION'
    require(counts.shape == (*SHAPE, 9) and counts.dtype.kind in 'iu'
            and ((counts >= 0) & (counts <= 1024)).all()
            and (counts[:, :, 1:] >= counts[:, :, :-1]).all()
            and np.array_equal((counts > 0).any(-1), danger), 'C5 support')
    groups = pairs(danger)
    require(danger.sum((0, 1)).tolist() == [0, 108, 288] and (truth == 'CONTACT').sum() == 44
            and [np.bincount([a[2] for a, _ in v], minlength=3).tolist()
                 for v in groups.values()] == [[0, 84, 48], [0, 48, 48]], 'C26 denominators')
    return truth, groups


def predictions(row, ids, counts):
    """Do not score or validate a hypothetical posterior after a positive reply."""
    missed = counts[..., CENTER] == 0
    result = {}
    for arm in ('prior', 'static', 'post'):
        prefix = 'post_' if arm == 'post' else ''
        valid = missed if arm != 'prior' else np.ones(SHAPE, bool)
        risk, site = row[prefix+'risk'], row[prefix+'site']
        require(risk.shape == SHAPE and site.shape == counts.shape, 'prediction dimensions')
        cols = np.flatnonzero((np.arange(9) != CENTER) | (arm == 'prior'))
        p, z = risk[valid], site[valid][:, cols]
        require(((0 <= p) & (p <= 1)).all() and np.isfinite(z).all(), 'invalid score')
        best = cols[z.argmax(1)]
        idx = (*np.where(valid), best)
        r = np.full(SHAPE, np.nan)
        tile = np.full(SHAPE, -1, int)
        points = np.full(SHAPE, -1, int)
        r[valid] = p
        tile[valid] = ids[idx[0], idx[1], best]
        points[valid] = counts[idx]
        result[arm] = dict(valid=valid, risk=r, tile=tile, points=points, hit=points > 0)
    return result


def quality(x, truth):
    active = x['valid']
    p, y, hit = (v[active] for v in (x['risk'], truth, x['hit']))
    danger, alert = y == 'PENETRATION', p >= .5
    return dict(n=len(p), danger=int(danger.sum()), brier=float(np.mean((p-danger)**2)),
                miss=int((danger & ~alert).sum()), false_free=int(((y == 'FREE') & alert).sum()),
                false_contact=int(((y == 'CONTACT') & alert).sum()), first_hit=int(hit.sum()),
                located_unalerted=int((hit & ~alert).sum()), alerted_hit=int((hit & alert).sum()))


def action_rows(name, views, ids, counts, truth):
    for key in np.ndindex(SHAPE):
        i, s, j = key
        row = dict(model=name, history=i, layout=i//7, family=i//28, event=EVENTS[i % 7],
                   side=s, metres=METRES[j], truth=truth[key], center=ids[i, s, CENTER],
                   center_points=counts[key][CENTER])
        for arm, view in views.items():
            for field in ('risk', 'tile', 'points'):
                row[arm+'_'+field] = view[field][key] if view['valid'][key] else None
        valid = views['post']['valid'][key]
        for field in ('risk', 'hit'):
            a, b = (views[k][field][key] for k in ('static', 'post'))
            row['delta_'+field] = float(b)-float(a) if valid else None
        yield row


def opposite(key):
    i, s, j = key
    return i, 1-s, j


def pair_rows(name, kind, keys, views, truth):
    """Control the simultaneous change on the opposite side of each event pair."""
    for pos, neg in keys:
        i, s, j = pos
        u, t, _ = neg
        row = dict(model=name, kind=kind, layout=i//7, family=i//28, metres=METRES[j],
                   pos_history=i, pos_side=s, pos_event=EVENTS[i % 7], neg_history=u,
                   neg_side=t, neg_event=EVENTS[u % 7], neg_truth=truth[neg])
        a, b = opposite(pos), opposite(neg)
        for arm, view in views.items():
            valid, p = view['valid'], view['risk']
            ok = valid[pos] and valid[neg]
            control = ok and kind == 'event' and valid[a] and valid[b]
            delta = p[pos]-p[neg] if ok else None
            other = p[a]-p[b] if control else None
            hit = view['hit'][pos] if ok else None
            metrics = dict(delta=delta, opposite_delta=other,
                           selective=int(delta > abs(other)) if control else None,
                           rank=int(delta > 0) if ok else None, hit=int(hit) if ok else None,
                           joint=int(delta > 0 and hit) if ok else None)
            row.update({arm+'_'+k: v for k, v in metrics.items()})
        for field in ('rank', 'hit', 'joint'):
            row['change_'+field] = (row['post_'+field]-row['static_'+field]
                                    if row['post_delta'] is not None else None)
        yield row


def summarize(rows):
    result = {}
    for key in ('prior', 'static', 'post'):
        arm = key+'_'
        valid = [r for r in rows if r[arm+'delta'] is not None]
        matched = [r for r in valid if r[arm+'selective'] is not None]
        margin = np.asarray([r[arm+'delta'] for r in valid])
        result[key] = dict(n=len(valid), win=int((margin > 0).sum()), tie=int((margin == 0).sum()),
                           loss=int((margin < 0).sum()), hit=sum(r[arm+'hit'] for r in valid),
                           joint=sum(r[arm+'joint'] for r in valid), controls=len(matched),
                           selective=sum(r[arm+'selective'] for r in matched),
                           selective_joint=sum(r[arm+'selective']*r[arm+'hit'] for r in matched))
    result['changes'] = {}
    for field in ('rank', 'hit', 'joint'):
        values = [r['change_'+field] for r in rows]
        result['changes'][field] = dict(gain=values.count(1), loss=values.count(-1))
    return result


def write(path, rows):
    with path.open('x', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return digest(path)


def run(out, models, ids, counts, truth):
    """Return JSON-compatible summaries and SHA-256 by relative CSV filename."""
    require(bool(models), 'no C5 models')
    truth, groups = validate(ids, counts, truth)
    actions, comparisons = [], []
    summary = dict(models={}, scope='Offline C5. All actions include V3 rejects. Static and post '
                   'require center misses on both sides of each comparison. Positive delta means '
                   'higher risk for penetration. Joint requires strict rank and a supported top '
                   'address. Selective requires delta above absolute opposite-side change. '
                   'Unissued posteriors are blank. Hypothetical probes do not count as purchases.')
    for name, row in models.items():
        views = predictions(row, ids, counts)
        actions.extend(action_rows(name, views, ids, counts, truth))
        item = dict(quality={k: quality(v, truth) for k, v in views.items()})
        for kind, keys in groups.items():
            rows = list(pair_rows(name, kind, keys, views, truth))
            comparisons.extend(rows)
            item[kind] = summarize(rows)
            item[kind]['by_length'] = [summarize([r for r in rows if r['metres'] == m])
                                       for m in METRES]
        summary['models'][name] = item
    files = {'contrast_actions.csv': actions, 'contrast_pairs.csv': comparisons}
    return summary, {key: write(out/key, rows) for key, rows in files.items()}
