"""M26. OUT FIT OWNERS MODEL. Development-only event swaps and original request ranks."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from . import indirect_score as judge
from .curve_fit import pinned
from .fullsensor_owners import MODEL


METHODS = [p+m for p in ('', 'rel_') for m in ('rgbd', 'hy', 'shifted', 'global_hy', 'together')]
TARGETS = ('active', 'any')
KNOWN = (9, 10, 11)


def receipts(out, fit, owners, model):
    pins, methods = judge.receipts(out, fit, owners)
    check(methods == METHODS, 'M26 method roster')
    pins['model'] = pinned(out, model)
    check(pins['model'] == MODEL == json.loads((owners/'done.json').read_bytes())['model'],
          'M23 model receipt')
    files = json.loads((model/'done.json').read_bytes())['files']
    check(digest(model/'cases.npz') == files['cases.npz'], 'M23 cases hash')
    return pins


def predictions(fit, model, ids, quiet):
    check(model['ids'].dtype.kind in 'iu' and np.array_equal(model['ids'], ids), 'M23 order')
    scores, actual = {}, {}
    for arm in ('hy', 'geometry'):
        alarm, risk = model[arm], model[arm+'_risk']
        check(alarm.shape == risk.shape == quiet.shape and alarm.dtype.kind in 'biu'
              and np.isin(alarm, (0, 1)).all() and risk.dtype.kind == 'f' and np.isfinite(risk).all()
              and (alarm[risk >= .5] == 1).all(), 'M23 alarm or risk '+arm)
        scores['m23_'+arm+'_risk'] = risk
        actual['m23_'+arm] = alarm[:, 0].astype(bool)
    check(np.array_equal(quiet, (model['hy'] == 0) & (model['geometry'] == 0)), 'M23 quiet')
    for target in TARGETS:
        for method in METHODS:
            key = target+'_'+method
            score = fit[key]
            check(score.shape == quiet.shape and score.dtype.kind == 'f' and np.isfinite(score).all(),
                  'OOF score '+key)
            scores[key] = score
    return scores, actual


def pairs(group, component, fold, linked, action, labels):
    """One directed pair per BLOCK/legal combination within event and dispatch."""
    check(group.shape == component.shape == fold.shape and group.dtype.kind in 'iu', 'event ids')
    rows = []
    for event in np.unique(group):
        h = np.flatnonzero(group == event)
        check(len(h) in (3, 4) and all((x[h] == x[h[0]]).all()
              for x in (component, fold, linked, action)), 'event size, partition or action')
        i, j, a = np.where(labels['danger'][h, None] & ~labels['danger'][None, h])
        no_fixed = ~labels['fixed'][h].any(axis=0)
        rows.append((h[i], h[j], a, no_fixed[a]))
    return tuple(np.concatenate(col) for col in zip(*rows))


def compare(scores, group, labels, swap, use):
    h, j, a = (x[use] for x in swap[:3])
    methods = {}
    for name, score in scores.items():
        bad, good = score[h, a], score[j, a]
        methods[name] = dict(win=int((bad > good).sum()), tie=int((bad == good).sum()),
                             loss=int((bad < good).sum()))
    return dict(n=len(h), events=len(np.unique(group[h])),
                event_actions=len(np.unique(np.column_stack((group[h], a)), axis=0)),
                legal_contact=int(labels['contact'][j, a].sum()), methods=methods)


def rank_original(ids, fold, baseline, scores):
    """Use all original requests, independent of labels, links and pair eligibility."""
    keys = np.array([sha256(f'm26:{h}:0'.encode()).hexdigest() for h in ids])
    selected, edges, orders = {}, {}, {}
    for name, score in scores.items():
        chosen = selected[name] = np.zeros(len(ids), bool)
        orders[name], edges[name] = {}, {}
        for k in judge.FOLDS:
            rows = np.flatnonzero(fold == k)
            n = int(baseline[rows].sum())
            order = rows[np.lexsort((keys[rows], -score[rows, 0]))]
            chosen[order[:n]] = True
            orders[name][k] = order
            edges[name][k] = judge.boundary(score[order, 0], n, False)
    return selected, edges, orders


def requests(keep, labels, actual, selected, edges, orders):
    danger, free, contact = (keep & labels[k][:, 0] for k in ('danger', 'free', 'contact'))

    def tally(mask):
        return dict(alarms=int((keep & mask).sum()), hit=int((danger & mask).sum()),
                    miss=int((danger & ~mask).sum()), false_free=int((free & mask).sum()),
                    false_contact=int((contact & mask).sum()))

    ranked = {}
    for name, mask in selected.items():
        bounds = [judge.hit_range(order, edges[name][k], danger, False)
                  for k, order in orders[name].items()]
        ranked[name] = dict(**tally(mask), hit_range=np.sum(bounds, axis=0).tolist())
    return dict(n=int(keep.sum()), danger=int(danger.sum()), free=int(free.sum()),
                contact=int(contact.sum()), actual={k: tally(v) for k, v in actual.items()},
                ranked=ranked)


def report(fit, owners, model):
    ids, fold, linked, quiet, labels, action, _ = judge.align(fit, owners)
    group = fit['group']
    scores, actual = predictions(fit, model, ids, quiet)
    selected, edges, orders = rank_original(ids, fold, actual['m23_hy'], scores)
    swap = pairs(group, owners['component'], fold, linked, action, labels)
    h, j, a, clean = swap
    check(labels['active'][h[clean], a[clean]].all(), 'fixed-free swap truth')
    slices = dict(no_fixed=clean, no_fixed_original=clean & (a == 0),
                  all_active=labels['active'][h, a], all_danger=labels['danger'][h, a])
    panels = dict(all=np.ones_like(linked), remote=~linked)
    for k in judge.FOLDS:
        panels[f'fold{k}'] = fold == k
        panels[f'remote_fold{k}'] = (fold == k) & ~linked
    tables = {}
    for name, keep in panels.items():
        contrasts = {k: compare(scores, group, labels, swap, mask & keep[h])
                     for k, mask in slices.items()}
        tables[name] = dict(pairs=contrasts,
                            original=requests(keep, labels, actual, selected, edges, orders))

    def example(i):
        return dict(history=int(ids[i]), event=int(group[i]), fold=int(fold[i]),
                    remote=bool(not linked[i]), action=0,
                    truth={k: bool(v[i, 0]) for k, v in labels.items()},
                    actual={k: bool(v[i]) for k, v in actual.items()},
                    score={k: float(v[i, 0]) for k, v in scores.items()},
                    ranked={k: bool(v[i]) for k, v in selected.items()})

    known = np.flatnonzero(np.isin(ids, KNOWN))
    check(len(known) == len(KNOWN) and len(np.unique(group[known])) == 1, 'known histories')
    raw = scores['active_rel_hy'][:, 0]
    lost = np.flatnonzero(clean & (a == 0) & (raw[h] < raw[j]))
    failure = None
    if len(lost):
        idx = min(lost, key=lambda r: (ids[h[r]], ids[j[r]]))
        failure = dict(danger=example(h[idx]), legal=example(j[idx]))
    misses = np.flatnonzero(labels['danger'][:, 0] & ~selected['active_rel_hy'])
    return dict(panels=tables, boundaries=edges, known=[example(i) for i in known],
                first_original_loss=failure, first_original_miss=example(misses[0]) if len(misses) else None,
                selected_ids={k: ids[mask].tolist() for k, mask in selected.items()})


def main(out, fit, owners, model):
    pins = receipts(out, fit, owners, model)
    with np.load(fit/'cases.npz') as f, np.load(owners/'cases.npz') as o, \
            np.load(model/'cases.npz') as m:
        result = report(f, o, m)
    with (out/'done.json').open('x') as fp:
        json.dump(dict(**pins, script=digest(Path(__file__)), data=judge.wide.DATA,
            methods=METHODS, **result,
            scope='Development diagnostics only. No execution, permissions or changed policy. '
            'Within event and dispatch compare each penetration to each legal FREE or CONTACT. '
            'Pairs share endpoints. Exact ties. Primary no_fixed excludes event-actions with '
            'any fixed penetration across the full event, for evaluation only. Both targets '
            'agree here. all_active includes active plus fixed overlap. all_danger includes '
            'fixed-only. active_ and any_ are OOF raw ranks, not probabilities. M23 risk scores '
            'exclude face override. Actual M23 binary alarms include it. Original dispatch 0 '
            'ranked by descending score within full fold then ascending SHA256 ASCII m26:{id}:0 '
            'at the actual M23 HY alarm count. Boundary size and taken concern the tied block. '
            'Hit ranges span its permutations. Remote slices these selections at linked=False. '
            'Examples use original requests. First strict no_fixed pair loss and first all-history '
            'rank miss by active_rel_hy in history ID order, null when absent.'),
            fp, separators=(',', ':'), allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
