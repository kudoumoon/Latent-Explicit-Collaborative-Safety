"""Score sealed H5 proposals. No ground truth allocated to the review policy."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import labels, comparisons, ordering
from experiments.E4_68G_relations.posterior import outcomes, private_csv
from .fit import G4, TARGETS, TILES, PUBLIC, digest, seal, f
from .paired import score

H2 = '2b8f0ebb3648055556cc46525878a768b0280f2c5d4d17cae59fde4056c76dd0'


def changing(y, pixels):
    rows = []
    for h, a in zip(*np.where(y), strict=True):
        for k in range(h//3*3, h//3*3 + 3):
            if not y[k, a]:
                diff = any(not np.array_equal(x[h, a], x[k, a]) for x in pixels)
                rows.append((h, k, a, int(diff)))
    h, k, a, diff = np.array(rows).T
    f.check(len(h) == 90 and diff.sum() == 23, 'paired H4 population')
    return h, k, a, diff.astype(bool)


def triples(p, y):
    t = y.reshape(-1, 3, y.shape[-1])
    est = p.reshape(t.shape)
    flip = t.any(1) & ~t.all(1)
    right = ((est >= .5) == t).all(1)
    least = np.where(t, est, np.inf).min(1)
    best = np.where(~t, est, -np.inf).max(1)
    residual = est - t
    level = (residual.mean(1)**2).mean()
    contrast = residual.var(1).mean()
    f.check(abs(level + contrast - (residual**2).mean()) < 1.e-12, 'variance identity')
    return dict(vary=int(flip.sum()), stable=int((~flip).sum()),
                both_rank=int((flip & (least > best)).sum()),
                both_class=int((flip & right).sum()), all_stable_right=int((~flip & right).sum()),
                brier_level=float(level), brier_within=float(contrast),
                stable_var=float(residual.var(1)[~flip].mean()),
                varying_var=float(residual.var(1)[flip].mean()))


def margins(p, prior, y, contact, gap):
    delta = p - prior
    return dict(**outcomes(p, prior, y, contact), raised=int((delta > 0).sum()),
                lowered=int((delta < 0).sum()), weak_dangers=int(gap.sum()),
                weak_alerts=int((gap & (p >= .5)).sum()))


def summary(p, before, action, held, pairs, gap):
    y, contact = held['y'], held['contact']
    h, k, a, diff = pairs
    result = margins(p, before, y, contact, gap)
    compare = comparisons(action, y, contact, p)
    f.check([compare[key]['n'] for key in ('swap', 'alt', 'did')] == [90, 208, 62],
            'pair universe')
    result['rank'] = {key: compare[key] for key in ('swap', 'alt', 'did')}
    result['logit_did'] = compare['logit']['did']
    result['triples'] = triples(p, y)
    result['pixels'] = {key: ordering((p[h, a] - p[k, a])[mask])
                        for key, mask in [('same', ~diff), ('different', diff)]}
    result['by_kind'] = [int(((held['kind'] == i) & y & (p >= .5)).sum()) for i in range(3)]
    return result


def effect(p, before, y, contact, gap):
    group = np.arange(len(y))//3
    def by(mask):
        return margins(p[mask], before[mask], y[mask], contact[mask], gap[mask])

    varying = y.reshape(-1, 3, 34).any(1) & ~y.reshape(-1, 3, 34).all(1)
    shift = np.repeat(varying, 3, 0)
    return dict(total=by(group >= 0), varying=by(shift), stable=by(~shift),
                parents=[by(group == i) for i in range(13)],
                folds=[by(group % 4 == i) for i in range(4)],
                leave_one=[by(group != i) for i in range(13)])


def paired_table(y, contact, pred):
    refs, base, cand = [], [], []
    for h, a in np.ndindex(y.shape):
        key = dict(group=h//3, history=h, action=a)
        status = 'PENETRATION' if y[h, a] else 'CONTACT' if contact[h, a] else 'FREE'
        refs.append(dict(**key, status=status))
        base.append(dict(**key, alert=bool(pred['before'][h, a] >= .5), cost=0))
        cand.append(dict(**key, alert=bool(pred['measured'][h, a] >= .5), cost=4))
    return score(refs, base, cand, stage='alert', budget=4, unit='three_frame_patch')


def replay_table(replay, held, pred):
    f.check(digest(replay/'done.json') == H2, 'H2 seal')
    info = json.loads((replay/'done.json').read_bytes())
    f.check(digest(replay/'actions.csv') == info['files']['actions.csv'], 'H2 table')
    with (replay/'actions.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    f.check([(int(x['h']), int(x['d'])) for x in rows] == list(np.ndindex(39, 34)),
            'H2 row order')
    def get(k):
        return np.array([float(row[k]) for row in rows]).reshape(39, 34)

    f.check(np.array_equal(get('prior'), pred['g4']) and np.array_equal(get('y'), held['y'])
            and np.array_equal(get('contact'), held['contact']), 'prior labels')
    pred.update(h2_before=get('relation_before'), h2_after=get('relation_local'))
    return get('center').astype(bool), get('geometry_hit').astype(bool)


def main(out, public, target, observed, trained, tiles, mapped, replay):
    receipt = json.loads((trained/'done.json').read_bytes())
    f.check(digest(public) == receipt['public'] == PUBLIC
            and digest(target) == receipt['target'] == TARGETS
            and digest(tiles/'done.json') == receipt['tiles'] == TILES
            and digest(mapped/'learned.npz') == receipt['g4'] == G4
            and digest(observed/'done.json') == receipt['observations']
            and digest(trained/'pred.npz') == receipt['predictions']
            and digest(trained/'features.npz') == receipt['features']
            and digest(trained/'fits.json') == receipt['fits'], 'sealed run')
    with np.load(public) as x, np.load(target) as t, np.load(trained/'pred.npz') as p:
        action, held, pred = x['action'], labels(t), dict(p)
    f.check(list(pred) == receipt['arms'] and all(p.shape == (39, 34)
            and np.isfinite(p).all() and (p >= 0.).all() and (p <= 1.).all()
            for p in pred.values()), 'warning scores')
    with np.load(tiles/'geometry.npz') as data:
        pixels = [data['pixels_'+k] for k in ('conflict', 'cleared', 'unknown')]
    y, contact = held['y'], held['contact']
    center, hit = replay_table(replay, held, pred)
    gap = y & ~center & ~hit
    f.check((y.sum(), contact.sum(), gap.sum()) == (345, 4, 170), 'class totals')
    pairs = changing(y, pixels)
    metrics = {k: summary(p, pred['before'], action, held, pairs, gap)
               for k, p in pred.items()}
    f.check(metrics['g4']['missed'] == 175 and metrics['h2_after']['missed'] == 189,
            'frozen scores')
    comparisons_to = ('before', 'g4', 'free', 'unpaired', 'flags', 'center_velocity',
                      'broadcast', 'reverse', 'shift1', 'shift2', 'shift3', 'wrong1', 'wrong2')
    effects = {k: effect(pred['measured'], pred[k], y, contact, gap) for k in comparisons_to}
    paid = paired_table(y, contact, pred)
    q = paid['alert']['overall']
    m = metrics['measured']
    f.check(q['candidate']['cost'] == 156 and q['scored'] == 1326
            and q['candidate']['missed_alerts'] == m['missed']
            and q['fixed'] == m['recovered'] + m['cleared_false']
            and q['introduced'] == m['new_miss'] + m['new_false'], 'accounting')
    rule = {key: margins(((pred['g4'] >= .5) | mask).astype(float), pred['g4'], y, contact, gap)
            for key, mask in [('center', center), ('hit', hit), ('both', center | hit)]}
    # A hard OR is a policy without a probability. Do not report its Brier.
    for row in rule.values():
        for key in ('brier', 'brier_change', 'improved', 'worsened', 'raised', 'lowered'):
            del row[key]
    h, k, a, diff = pairs
    with np.load(trained/'features.npz') as x:
        features = x['measured']
        different = (features[h, a] != features[k, a]).any(-1)
        votes = dict(different=int(different.sum()),
                     same_pixel_different=int((~diff & different).sum()),
                     different_pixel_different=int((diff & different).sum()))
    rows = [dict(h=i, a=j, y=int(y[i, j]), contact=int(contact[i, j]),
                 center=int(center[i, j]), hit=int(hit[i, j]), kind=int(held['kind'][i, j]),
                 **{name: float(p[i, j]) for name, p in pred.items()})
            for i, j in np.ndindex(y.shape)]
    private_csv(out/'actions.csv', rows)
    cases = [r for r in rows if (r['before'] >= .5) != (r['measured'] >= .5)
             or (r['h'], r['a']) in {(33, 10), (34, 10), (33, 29), (34, 29), (6, 24), (6, 9)}]
    seal(out, trained=digest(trained/'done.json'), replay=H2, metrics=metrics,
         effects=effects, rule=rule, votes=votes, paired=paid, cases=cases,
         actions=digest(out/'actions.csv'), scope='F3 train only, no permissions or execution')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
