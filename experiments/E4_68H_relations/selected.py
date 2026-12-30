"""H4: isolate feedback at the user's actual Action axis. Frozen, post hoc."""
import json
from pathlib import Path
import sys

import numpy as np

from . import second as s
from . import replay as r
from .complement import VARIANTS, f


def pick_second(a, choice):
    f.check(a.shape == (39, 34, 4) and choice.shape == a.shape[:2]
            and ((choice >= 1) & (choice < 4)).all(), 'second choice')
    return np.take_along_axis(a, choice[..., None], -1)[..., 0]


def activated(masks, choice):
    seen = np.arange(4)[None, None] == choice[..., None]
    seen[:, :, 0] = True
    return np.where(seen[..., None, None], masks['local'], masks['before'])


def move_updates(masks, shift):
    """Destructive edit of the response, holding public facts fixed."""
    pre, post = masks['before'], masks['local']
    drop = np.roll(pre & ~post, shift, axis=2)
    extra = np.roll(post & ~pre, shift, axis=2)
    return (pre & ~drop) | extra


def counterfactual(ids, pixels, masks, y, actions):
    """Register by actual address. A non-common site contributes no comparison."""
    rows = []
    for h in range(39):
        for k in range(h//3*3, h//3*3+3):
            for a in np.flatnonzero(y[h] & ~y[k]):
                f.check(np.allclose(actions[h, a], actions[k, a], atol=1.e-9, rtol=0.),
                        'movement mismatch')
                same, l, q = np.intersect1d(ids[h], ids[k], return_indices=True)
                def changed(v):
                    return bool((v[h, a, l] != v[k, a, q]).any())
                rows.append(dict(group=h//3, common=len(same),
                                 pixel=any(changed(v) for v in pixels),
                                 pre=changed(masks['before']), post=changed(masks['local']),
                                 update=changed(masks['before'] ^ masks['local'])))
    f.check(len(rows) == 90, 'history comparisons')
    def counts(data):
        return dict(n=len(data), groups=len({d['group'] for d in data}),
                    pixel=sum(d['pixel'] for d in data), pre=sum(d['pre'] for d in data),
                    post=sum(d['post'] for d in data), update=sum(d['update'] for d in data),
                    lost=sum(d['pixel'] and not d['update'] for d in data),
                    gained=sum(not d['pre'] and d['post'] for d in data))
    return dict(by_overlap=[counts([r for r in rows if r['common'] == i]) for i in range(5)],
                common=counts([r for r in rows if r['common']]))


def main(out, public, target, tiles, trained, replies, mapped, previous):
    meta = json.loads((trained/'done.json').read_bytes())
    old = json.loads((previous/'done.json').read_bytes())
    f.check(f.sha(public) == r.PUBLIC and f.sha(target) == meta['target']
            and f.sha(tiles/'done.json') == meta['tiles']
            and f.sha(trained/'done.json') == old['trained'], 'H4 prerequisites')
    with np.load(public) as raw:
        action = raw['action']
    with np.load(mapped/'learned.npz') as g:
        prior = g['risk'].astype(float)
    result, cases = {}, []
    for name in ('geometry', 'point'):
        file = name+'.npz'
        book = r.purchases(tiles, name)
        f.check(f.sha(trained/file) == meta['files'][file], 'H3 scores')
        with np.load(trained/file) as data:
            scores = np.stack([data[f'scores_{j}'] for j in f.SEEDS])
            take = {key: s.verify_choice(data, key)
                    for key in (*VARIANTS, 'wrong', 'empty', 'sync')}
        # All selectable predictions are already fixed. No pooling across possible actions.
        picks = {key: p.argmax(-1)+1 for key, (_, p) in take.items()}
        picks['shared'] = np.broadcast_to(take['reply'][0][:, None], (39, 34))
        picks['original'] = np.ones((39, 34), int)
        with np.load(target) as t:
            proxy = r.take(r.r.annotations(t)['sync']['noncenter'], book['ids'])
        held = r.labels(target, replies, book['ids'], mapped)
        y, contact = held['y'], held['contact']
        silent = y & (prior < .5) & ~held['center']
        possible = y & ~proxy[..., 0] & proxy[..., 1:].any(-1)
        varied = possible & ~proxy[..., 1:].all(-1)
        mask = r.masks(book)
        with np.load(tiles/file) as data:
            pixels = [data['pixels_'+field] for field in ('conflict', 'cleared', 'unknown')]
        pairs = counterfactual(book['ids'], pixels, mask, y, action)
        def response(m):
            return r.apply(scores, m).mean(0)
        pre, post, first = (response(mask[k]) for k in ('before', 'local', 'first'))
        f.check(np.array_equal(response(move_updates(mask, 0)), post), 'identity')
        effects = {}
        for shift in range(4):
            pred = response(move_updates(mask, shift))
            effects[str(shift)] = dict(
                score=r.outcomes(pred, pre, y, contact),
                vs_true=r.outcomes(pred, post, y, contact),
                paired=r.sensitivity(r.score(post, pre, action, held)['parents'],
                                     r.score(pred, pre, action, held)['parents']))
        def retrieved(i):
            return y & (proxy[..., 0] | pick_second(proxy, i))
        by_arm = {k: retrieved(c) for k, c in picks.items()}
        base = by_arm['reply']
        summary = {}
        for arm, choice in picks.items():
            hits = by_arm[arm]
            p = response(activated(mask, choice))
            changes = choice != picks['reply']
            stats = dict(sync=int(hits.sum()), by_group=s.groups(hits),
                         silent=int((hits & silent).sum()),
                         switched=int(changes.sum()), meaningful=int((changes & varied).sum()),
                         reply_minus=s.compare(base, hits), score=r.outcomes(p, first, y, contact),
                         combined=r.outcomes(np.maximum(p, prior), np.maximum(first, prior), y, contact))
            if arm in take:
                diff = abs(take['reply'][1] - take[arm][1])
                stats.update(max_delta=float(diff.max()), mean_delta=float(diff.mean()),
                             score_affected=int(diff.any(-1).sum()))
            summary[arm] = stats
        f.check(summary['shared']['sync'] == old['pools'][name]['two']['reply']['sync']
                and summary['original']['sync'] == old['pools'][name]['two']['original']['sync'],
                'two-seat replay')
        result[name] = dict(pairs=pairs, selected=summary, shifts=effects,
                            available=int(possible.sum()), discriminating=int(varied.sum()),
                            first=int((proxy[..., 0] & y).sum()))
        for h, a in np.ndindex(y.shape):
            cases.append(dict(policy=name, h=h, d=a,
                              **{key:int(v[h,a]) for key,v in picks.items()},
                              **{f'hit_{key}':int(v[h,a]) for key, v in by_arm.items()}))
    r.private_csv(out/'requests.csv', cases)
    r.seal(out, trained=f.sha(trained/'done.json'), previous=f.sha(previous/'done.json'),
           requests=f.sha(out/'requests.csv'), cost_per_arm=39*34*2*429, pools=result)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
