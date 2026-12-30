"""Post-scope, precommitted mixed retrieval. Score only chosen receipts."""
from pathlib import Path
import json
import sys

import numpy as np

from . import replay as r
from .second import compare
from experiments.E4_68G_relations.surface_risk import G4
from .ledger import f

MODES = ('geometry', 'point', 'first_point', 'alternate', 'forecast', 'silent')


def choose(mode, addresses, forecast, unserved):
    """Choose four distinct tickets before observing ANY reply."""
    f.check(addresses.shape == (39, 8) and forecast.shape == (39, 34, 8)
            and unserved.shape == (39, 34) and mode in MODES and np.isfinite(forecast).all()
            and ((forecast >= 0) & (forecast <= 1)).all(), 'pre-query shape')
    fixed = dict(geometry=[0, 1, 2, 3], point=[4, 5, 6, 7],
                 first_point=[0, 4, 5, 6, 7], alternate=[0, 4, 1, 5, 2, 6, 3, 7])
    picks = []
    for h, ids in enumerate(addresses):
        held = []
        used = set()
        if mode in fixed:
            for j in fixed[mode]:
                if ids[j] not in used and len(held) < 4:
                    held.append(j)
                    used.add(ids[j])
        else:
            weights = unserved[h].astype(float) if mode == 'silent' else np.ones(34)
            for step in range(4):
                gain = np.sort(forecast[h]*weights[:, None], axis=0).sum(0)
                gain[np.isin(ids, list(used))] = -np.inf
                j = int(gain.argmax()) if step else 0
                held.append(j)
                used.add(ids[j])
                weights *= 1.-forecast[h, :, j]
        f.check(len(used) == 4, 'duplicate or incomplete policy')
        picks.append(held)
    return np.array(picks)


def extract(array, choice):
    f.check(array.shape[:3] == (39, 34, 8), 'pooled source order')
    return array[np.arange(39)[:, None], :, choice].swapaxes(1, 2)


def pool_union(bank, ids):
    """Validate the two slates separately. A shared location contributes only once."""
    f.check(ids.shape == (39, 8), 'two slates of four')
    return r.take(bank, ids[:, :4]).any(-1) | r.take(bank, ids[:, 4:]).any(-1)


def main(out, public, target, tiles, trained, replies, mapped, tickets):
    meta = json.loads((trained/'done.json').read_bytes())
    f.check(meta['tiles'] == f.sha(tiles/'done.json') and meta['target'] == f.sha(target)
            and meta['tickets'] == f.sha(tickets) == r.TICKETS and f.sha(public) == r.PUBLIC
            and f.sha(mapped/'learned.npz') == G4, 'joint input seals')
    for name in ('geometry.npz', 'point.npz'):
        f.check(f.sha(trained/name) == meta['files'][name], 'same-fold inference')
    fixed = r.addresses(tickets)
    ids = np.concatenate([fixed[k] for k in ('geometry', 'point')], axis=1)
    scores, prediction = [], []
    for policy in ('geometry', 'point'):
        with np.load(trained/(policy+'.npz')) as data:
            prediction.append(np.mean([data[f'sync_{s}'] for s in f.SEEDS], 0, dtype=float))
            scores.append(np.stack([data[f'scores_{s}'] for s in f.SEEDS]))
    prediction = np.concatenate(prediction, axis=2)
    scores = np.concatenate(scores, axis=3)
    eq = ids[:, :, None] == ids[:, None, :]
    f.check((np.where(eq[:, None], abs(prediction[..., None]-prediction[:, :, None, :]), 0.)
             < 1.e-5).all(), 'ticket-invariant forecasts')
    with np.load(public) as raw:
        free = r.coverage(raw).any(-1)
    with np.load(mapped/'learned.npz') as g:
        prior = g['risk'].astype(float)
    base = (prior >= .5) | free
    plans = {m: choose(m, ids, prediction, ~base) for m in MODES}
    files = {}
    f.write(out, 'plans', plans, files)
    # Only now retrieve the measured responses. Full-pool references below are scorer-only.
    pools = [r.purchases(tiles, k) for k in ('geometry', 'point')]
    f.check(np.array_equal(np.concatenate([p['ids'] for p in pools], axis=1), ids), 'pool order')
    ledger = {k: np.concatenate([p[k] for p in pools], axis=2) for k in pools[0] if k != 'ids'}
    with np.load(target) as data:
        tables = r.r.annotations(data)
    sync = pool_union(tables['sync']['noncenter'], ids)
    results, masks = {}, {}
    for name, plan in plans.items():
        address = np.take_along_axis(ids, plan, 1)
        held = r.labels(target, replies, address, mapped)
        y, contact = held['y'], held['contact']
        book = {k: extract(v, plan) for k, v in ledger.items()}
        states = r.masks(book)
        f.check(np.array_equal(book['hit'].any((-1, -2)), held['hit']), 'bad gather')
        logits = np.stack([extract(v, plan) for v in scores])
        pre, post = (r.apply(logits, states[k]).mean(0) for k in ('before', 'local'))
        found = y & held['sync']
        remaining = y & ~base
        masks[name] = found
        results[name] = dict(
            sync=int(found.sum()), source=int((y & held['source']).sum()),
            static=int((y & held['static']).sum()), residual=int((remaining & found).sum()),
            by_group=found.reshape(13, -1).sum(-1).tolist(),
            projected=r.alert(base | held['hit'], base, y, contact),
            pre=r.outcomes(pre, pre, y, contact), post=r.outcomes(post, pre, y, contact),
            added=r.outcomes(np.maximum(post, prior), np.maximum(pre, prior), y, contact),
            versus_g4=r.change(prior, np.maximum(post, prior), y, contact))
    for k, s in results.items():
        s['vs_point'] = compare(masks[k], masks['point'])
        s['vs_geometry'] = compare(masks[k], masks['geometry'])
    upper = sync & y
    f.check(np.array_equal(upper, masks['point'] | masks['geometry']), 'pool union')
    r.seal(out, plans=files, trained=f.sha(trained/'done.json'), cost=39*4*143*3, methods=results,
           union=int(upper.sum()), union_residual=int((upper & ~base).sum()),
           union_addresses=sum(len(np.unique(row)) for row in ids))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
