"""Offline C5 sensitivity of a fixed first nomination and a fixed-price queue."""
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from wms.safemove import require
from . import contrast, evaluate, intervene, replay, service, train


ARMS = ('H', 'geometry', 'top', 'equal_target', 'equal_control', 'both')


def masks(scores, price, caps):
    """Rows are in history, side, prefix order. Stable ties retain this order."""
    require(scores.ndim == 2 and scores.shape[1] == 2
            and ((scores >= 0) & (scores <= 1)).all(), 'queue scores')
    risk, q = scores.T
    union = np.maximum(risk, q)
    result = dict(risk=risk >= .5, q=q >= .5, union=union >= .5)
    for name, signal, prices in (('risk', risk, caps), ('q', q, caps),
                                 ('union', union, (price,))):
        order = np.argsort(-signal, kind='stable')
        for cap in prices:
            require(0 <= cap <= len(order), 'queue cap')
            selected = np.zeros(len(order), bool)
            selected[order[:cap]] = True
            result[f'{name}_{cap}'] = selected
    return result


def change(scores, idx, new, before, hit, price, caps):
    """One independent replacement. Every other request and every physical reply stays fixed."""
    altered = scores.copy()
    altered[idx] = new
    after = masks(altered, price, caps)
    rows = {}
    for name, active in after.items():
        original = before[name]
        entered = np.flatnonzero(active & ~original)
        left = np.flatnonzero(original & ~active)
        require(len(entered) <= 1 and len(left) <= 1 and
                ('_' not in name or active.sum() == original.sum()), 'single-request spending')
        delta = int(hit[entered].sum())-int(hit[left].sum())
        fixed = int((active & hit).sum())
        require(fixed == int((original & hit).sum())+delta, 'fixed-count conservation')
        rows[name] = dict(paid=int(active.sum()), fixed=fixed, delta=delta, selected=bool(active[idx]),
                          entered=entered.tolist(), left=left.tolist())
    return dict(risk=float(new[0]), q=float(new[1]), delta_risk=float(new[0]-scores[idx, 0]),
                delta_q=float(new[1]-scores[idx, 1]), queues=rows)


@torch.no_grad()
def score(reader, keys, score, proof, last, pos):
    """Only the recipient is evaluated. Even q uses the original address after swapping."""
    p, n = keys
    require(p[1:] == n[1:] and p[0]//7 == n[0]//7, 'sibling alignment')
    side, j = p[1:]
    ix = [2*k[0]+side for k in keys]
    model, stats = reader.models[train.s.chosen.old.FOLD[p[0]]]
    x, g = train.normalize(reader.raw[ix].double(), reader.geom[ix, :j+1], stats)
    variants, info = intervene.variants(x.numpy(), g.numpy(), score, proof, last)
    require(info['top'] == pos and info['control'] >= 0, 'matched control')
    names = ('base', *ARMS)
    batch = [torch.from_numpy(np.stack([variants[name][i][0] for name in names])) for i in (0, 1)]
    state = model.observe(*batch)
    flags = torch.zeros(state.shape[:-1], dtype=torch.bool)
    hazard, source, q, _ = model.read(state, flags)
    risk = hazard[..., 0].logsumexp(1).sigmoid()
    np.testing.assert_allclose(source[0, :, 0].logsumexp(0).numpy(), score, atol=1.e-9, rtol=1.e-8)
    output = torch.stack((risk, q[:, -1, 0, pos].sigmoid()), dim=1).numpy()
    return info, dict(zip(names, output, strict=True))


def aggregate(rows):
    result = {}
    for arm in ARMS:
        entries = [r['arms'][arm] for r in rows]
        stats = dict(risk_down=sum(x['delta_risk'] < 0 for x in entries),
                     q_down=sum(x['delta_q'] < 0 for x in entries), queues={})
        for name in entries[0]['queues']:
            records = [x['queues'][name] for x in entries]
            stats['queues'][name] = dict(
                changed=sum(bool(x['entered'] or x['left']) for x in records),
                gained=sum(x['delta'] > 0 for x in records),
                lost=sum(x['delta'] < 0 for x in records),
                paid=[x['paid'] for x in records], fixed=[x['fixed'] for x in records])
        result[arm] = stats
    return dict(n=len(rows), indices=[r['index'] for r in rows], arms=result)


def audit(reader, decoded, truth):
    counts, ids = reader.bank['counts'], reader.ids
    truth, groups = contrast.validate(ids, counts, truth)
    allowed = reader.base == 'PASS'
    keys = np.argwhere(allowed)
    site = decoded['site']
    pos = site[allowed].argmax(-1)
    index = np.arange(len(keys))
    risk = decoded['risk'][allowed]
    q = decoded['q'][allowed][index, pos]
    scores = np.column_stack((risk, q))
    points = counts[allowed][index, pos]
    hit = points > 0
    danger = truth[allowed] == 'PENETRATION'
    require(len(keys) == 640 and danger.sum() == 28 and not (hit & ~danger).any(), 'scope')
    price = int((scores.max(-1) >= .5).sum())
    caps = replay.CAPS['self']
    before = masks(scores, price, caps)
    require(np.array_equal(before['union'], before[f'union_{price}']), 'union cost')
    baseline = {name: dict(paid=int(v.sum()), fixed=int((v & hit).sum()),
                           members=np.flatnonzero(v).tolist()) for name, v in before.items()}
    # A full C26 reply lookup is an offline counterfactual, never a free online observation.
    catalog = [dict(key=k.tolist(), tile=int(ids[k[0], k[1], a]), points=int(b), danger=bool(y))
               for k, a, b, y in zip(keys, pos, points, danger, strict=True)]
    lookup = {tuple(k): i for i, k in enumerate(keys)}
    rows = []
    for pair, (p, n) in enumerate(groups['event']):
        if p not in lookup:
            continue
        idx = lookup[p]
        info, values = score(reader, (p, n), site[p], counts[p] > 0,
                             counts[p[:2]+(-1,)] > 0, int(pos[idx]))
        np.testing.assert_allclose(values['base'], scores[idx], atol=1.e-9, rtol=1.e-8)
        np.testing.assert_allclose(values['both'], [decoded['risk'][n], decoded['q'][n][pos[idx]]],
                                   atol=1.e-9, rtol=1.e-8)
        event = 'remove' if p[0] % 7 == 0 else 'move'
        require((p[0] % 7, n[0] % 7) ==
                ((0, p[1]+1) if event == 'remove' else (p[1]+5, 0)), 'event')
        arms = {arm: change(scores, idx, values[arm], before, hit, price, caps) for arm in ARMS}
        rows.append(dict(pair=pair, event=event, index=idx, history=int(p[0]), donor=int(n[0]),
                         side=int(p[1]), metres=contrast.METRES[p[2]], tile=catalog[idx]['tile'],
                         points=int(points[idx]), risk=float(risk[idx]), q=float(q[idx]),
                         selected={k: bool(v[idx]) for k, v in before.items()}, locations=info,
                         arms=arms))
    strata = {event: [r for r in rows if r['event'] == event] for event in ('remove', 'move')}
    require(len({r['index'] for r in rows}) == 8 and
            all(len(v) == 4 for v in strata.values()), 'eight matched V3 unsafe passes')
    return dict(n=8, approved=640, unsafe=28, union_price=price, caps=list(caps), baseline=baseline,
                groups={k: aggregate(v) for k, v in dict(all=rows, **strata).items()},
                cases=rows, catalog=catalog, scope=(
                    'Post hoc C5 counterfactual replay using archived C26 physical replies. '
                    'One dangerous V3 pass receives normal sibling inputs at a time. The '
                    'recipient truth, original nomination and physical replies stay fixed. '
                    'The catalog maps zero-based member indices to history, side and prefix. '
                    'Each purchased block costs 1024 depth pixels. Unsuffixed queues use 0.5. '
                    'Suffixed queues keep exact costs and break ties in catalog order. '
                    'Union ranks by max(risk,q) at original union cost. Equal arms match '
                    'fold-normalized hidden L2 and use labels to define sites. Hybrid inputs '
                    'may be off distribution. Independent replays cannot be added as gains.'))


def main(out, folder, pin, capture, cp, cache, seg, labels):
    reader = service.Service(folder, pin, capture, cp, cache, seg)
    receipt, pred = evaluate.read(folder, pin)
    decoded = evaluate.decode(pred, np.zeros(contrast.SHAPE, dtype=bool))
    meta = replay.m.check(labels, replay.m.PIN)
    ref = replay.m._npz(labels/'private.npz', meta['private'], ('base', 'truth', 'ids', 'event'))
    require(np.array_equal(ref['base'], reader.base) and np.array_equal(ref['ids'], reader.ids),
            'reference alignment')
    summary = audit(reader, decoded, ref['truth'])
    files = {'summary.json': dump(out/'summary.json', summary)}
    print('sealed', dump(out/'done.json', dict(script=digest(__file__), train=pin,
        capture=cp, cache=train.s.CACHE, seg=train.SEG, labels=replay.m.PIN,
        intervention=digest(intervene.__file__), predictions=receipt['predictions'], files=files)))


if __name__ == '__main__':
    torch.set_num_threads(1)
    _, out, folder, pin, capture, cp, cache, seg, labels = sys.argv
    main(Path(out), Path(folder), pin, Path(capture), cp, Path(cache), Path(seg), Path(labels))
