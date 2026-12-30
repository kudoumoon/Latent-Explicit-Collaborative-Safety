"""Post-seal score of conditional second-ticket choices, bounds and interventions."""
from pathlib import Path
import sys
import json

import numpy as np

from . import replay as r
from .complement import VARIANTS, independent, f


def paid_pick(value, address):
    f.check(value.shape[2] == 4 and value.shape[:2] == (39, 34) and address.shape == (39,),
            'source axes')
    return value[np.arange(39), :, address]


def union(value, address):
    return value[:, :, 0] | paid_pick(value, address)


def replay_masks(active, choice):
    indices = np.arange(4)[None, :]
    paid = (indices == 0) | (indices == choice[:, None])
    return np.where(paid[:, None, :, None, None], active['local'], active['before'])


def groups(v):
    return v.reshape(13, -1).sum(-1).astype(int).tolist()


def verify_choice(data, mode):
    terms = [data[f'{mode}_{k}'].astype(float) for k in f.SEEDS]
    if mode == 'sync':
        terms = [independent(t) for t in terms]
    p = np.mean(terms, 0)
    f.check(p.shape == (39, 34, 3) and ((p >= 0) & (p <= 1)).all(), 'invalid probabilities')
    idx = 1+np.sort(p, axis=1).sum(axis=1).argmax(axis=1)
    f.check(np.array_equal(idx, data[mode]), 'order identity')
    return idx, p


def compare(a, b):
    gain, loss = a & ~b, ~a & b
    delta = np.array(groups(a))-np.array(groups(b))
    return dict(gain=int(gain.sum()), loss=int(loss.sum()), delta=delta.tolist(),
                leave_min=int(delta.sum()-delta.max()), leave_max=int(delta.sum()-delta.min()))


def pool(policy, data, book, held, prior, tables, active):
    ids = book['ids']
    y, contact = held['y'], held['contact']
    proxy, src = (r.take(tables[k]['noncenter'], ids) for k in ('sync', 'source'))
    truth = proxy[:, :, 1:] & ~proxy[:, :, :1]
    room = y & ~(prior >= .5) & ~held['center']
    raw = np.stack([data[f'scores_{s}'] for s in f.SEEDS])
    f.check(np.isfinite(raw).all(), 'H2 source replay')
    first = r.apply(raw, active['first']).mean(0)
    before = r.apply(raw, active['before']).mean(0)
    gains = (truth & y[:, :, None]).sum(1)
    choices = {'original': np.ones(39, int), 'oracle': gains.argmax(1)+1}
    metrics, rank = {}, {}
    for name in (*VARIANTS, 'wrong', 'empty', 'sync'):
        choices[name], prob = verify_choice(data, name)
        rank[name] = dict(brier=float(((truth-prob)**2).mean()), positives=int(truth.sum()),
                          observations=truth.size, per_seed=[])
        for seed in f.SEEDS:
            p = data[f'{name}_{seed}'].astype(float)
            j = 1+np.sort(independent(p) if name == 'sync' else p, axis=1).sum(axis=1).argmax(1)
            rank[name]['per_seed'].append(int((union(proxy, j) & y).sum()))
    labels = {name: union(proxy, choice) & y for name, choice in choices.items()}
    baseline = labels['original']
    trace = {}
    for name, choice in choices.items():
        exact = labels[name]
        gained = exact & ~proxy[:, :, 0]
        updated = r.apply(raw, replay_masks(active, choice)).mean(0)
        observed = union(book['hit'].any(-1), choice)
        flags = (prior >= .5) | held['center'] | observed
        metrics[name] = dict(
            sync=int(exact.sum()), by_parent=groups(exact), new=int(gained.sum()),
            source=int((union(src, choice) & y).sum()), residual_sync=int((room & exact).sum()),
            joint=int((exact & (updated >= .5)).sum()), switched=int((choice != 1).sum()),
            changes=r.outcomes(updated, first, y, contact),
            g4_union=r.outcomes(np.maximum(updated, prior), np.maximum(first, prior), y, contact),
            projected=r.split(observed, y, contact),
            outside_center=r.split(observed & ~held['center'], y, contact),
            already_warned=r.split(observed & ~held['center'] & (prior >= .5), y, contact),
            geometry=r.alert(flags, (prior >= .5) | held['center'], y, contact),
            versus_original=compare(exact, baseline), versus_before=compare(exact, labels['before']),
            rank=rank.get(name))
        trace[name] = (choice, exact, updated)
    cases = []
    for h in range(39):
        row = dict(policy=policy, h=h, one=int((proxy[h, :, 0] & y[h]).sum()),
                   all_hits=int((proxy[h].any(-1) & y[h]).sum()))
        for name, (j, hits, updated) in trace.items():
            row[name+'_index'] = int(j[h])
            row[name+'_sync'] = int(hits[h].sum())
            row[name+'_raised'] = int(((first[h] < .5) & (updated[h] >= .5) & y[h]).sum())
        cases.append(row)
    comparisons = {}
    for ref in ('depth', 'before', 'empty', 'wrong', 'sync'):
        comparisons[ref] = dict(
            rerouted=int((choices['reply'] != choices[ref]).sum()),
            **compare(labels['reply'], labels[ref]))
    return dict(
        scope=dict(one=int((y & proxy[:, :, 0]).sum()), four=int((y & proxy.any(-1)).sum()),
                   selectable=int((gains.min(1) != gains.max(1)).sum()),
                   max_gain=int(gains.max(1).sum()), residual=int(room.sum())),
        initial=r.outcomes(before, before, y, contact), first=r.outcomes(first, before, y, contact),
        two=metrics, reply_vs=comparisons), cases


def overlap(left, right, mask):
    return dict(n=int(mask.sum()), both=int((mask & left & right).sum()),
                geometry=int((mask & left & ~right).sum()), point=int((mask & ~left & right).sum()),
                neither=int((mask & ~left & ~right).sum()))


def main(out, target, tiles, trained, replies, mapped):
    meta = json.loads((trained/'done.json').read_bytes())
    f.check(meta['tiles'] == f.sha(tiles/'done.json') and meta['target'] == f.sha(target)
            and tuple(meta['variants']) == VARIANTS, 'frozen model')
    for k, v in meta['files'].items():
        f.check(Path(k).name == k and f.sha(trained/k) == v, 'H3 seal')
    with np.load(target) as data:
        tables = r.r.annotations(data)
    with np.load(mapped/'learned.npz') as data:
        prior = data['risk'].astype(float)
    pools, traces, hits = {}, [], {}
    for policy in ('geometry', 'point'):
        book = r.purchases(tiles, policy)
        held = r.labels(target, replies, book['ids'], mapped)
        with np.load(trained/(policy+'.npz')) as pred:
            result, cases = pool(policy, pred, book, held, prior, tables, r.masks(book))
        pools[policy] = result
        hits[policy] = held['sync']
        traces.extend(cases)
    y = held['y']
    masks = dict(all=y, warned=y & (prior >= .5), missed=y & (prior < .5),
                 residual=y & (prior < .5) & ~held['center'])
    cross_four = {k: overlap(hits['geometry'], hits['point'], v) for k, v in masks.items()}
    r.private_csv(out/'selection.csv', traces)
    r.seal(out, trained=f.sha(trained/'done.json'), cross_four=cross_four, pools=pools,
           selections=f.sha(out/'selection.csv'))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
