"""M28. Score frozen raw predictions only. OUT LEARN FIT OWNERS MODEL REPORT."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from . import action_order as order, indirect_score as judge, relative_events as ev
from .curve_fit import pinned


METHODS = [f'{target}_{mode}_{arm}' for target in ('active', 'any')
           for mode in ('movement', 'history', 'cross')
           for arm in ('rgbd', 'hy', 'shifted', 'global_hy', 'together')]


def receipts(out, learn, fit, owners, model, report):
    pins = ev.receipts(out, fit, owners, model)
    learn_key, ref_key = pinned(out, learn), pinned(out, report)
    ref = json.loads((report/'done.json').read_bytes())
    check(all(ref[k] == v for k, v in pins.items()), 'M27 parent mismatch')
    info = json.loads((learn/'done.json').read_bytes())
    check(all(info[k] == pins[k] for k in ('fit', 'owners')) and
          info['features'] == json.loads((fit/'done.json').read_bytes())['features'],
          'M28 parent mismatch')
    check(digest(learn/'cases.npz') == info['files']['cases.npz'], 'M28 cases hash')
    return dict(**pins, learn=learn_key, report=ref_key), info['methods'], ref


def new_scores(learn, methods, controls, ids, fold):
    check(methods == METHODS and not set(methods).intersection(controls), 'M28 method roster')
    for k, values in (('ids', ids), ('fold', fold)):
        check(learn[k].dtype.kind in 'iu' and np.array_equal(learn[k], values), 'M28 '+k)
    scores = {k: learn[k] for k in methods}
    for k, x in scores.items():
        check(x.shape == judge.SHAPE and x.dtype.kind == 'f' and np.isfinite(x).all(),
              'M28 raw score '+k)
    return scores


def alternatives(group, labels, action, length):
    """Same-history extended actions only. Exclude fixed risk anywhere in the event."""
    eligible = np.zeros_like(labels['fixed'])
    for event in np.unique(group):
        rows = group == event
        eligible[rows] = ~labels['fixed'][rows].any(0)
    return judge.alternatives(eligible, dict(danger=labels['active'],
                                            free=labels['free'] | labels['contact']),
                              action, length)


def matrix(score, q):
    i, j, a, b = q.T
    return np.column_stack((score[i, a], score[i, b], score[j, a], score[j, b]))


def intersection(values, q, use, group, component):
    x, z, w, t = values.T
    accepted = np.flatnonzero(use & (np.minimum(x, t) > np.maximum(z, w)))
    rows = q[accepted, 0]
    return dict(four=len(rows), events=np.unique(group[rows]).tolist(),
                components=np.unique(component[rows]).tolist(), accepted=accepted.tolist())


def evaluate(learn, fit, owners, model, methods, ref):
    ids, fold, linked, quiet, labels, action, length = judge.align(fit, owners)
    check((action[:, 1] == 0).all(), 'STOP displacement')
    group, component = fit['group'], owners['component']
    controls, actual = ev.predictions(fit, model, ids, quiet)
    scores = {**controls, **new_scores(learn, methods, controls, ids, fold)}
    selected, edges, orders = ev.rank_original(ids, fold, actual['m23_hy'], scores)
    swap = ev.pairs(group, component, fold, linked, action, labels)
    h, _, a, clean = swap
    equal_pairs = alternatives(group, labels, action, length)
    events, q, equal = order.cases(group, labels, length)
    i, r, u, v = q.T
    crossed = np.column_stack((ids[i], ids[r], u, v, equal)).tolist()
    check(crossed == ref['crossed'] and {str(k): val for k, val in events.items()} == ref['event_bound'],
          'M27 crossed rows or event bounds')
    check(clean.sum() == sum(t for t, _ in events.values()) == 349 and
          (clean & (a == 0)).sum() == 86 and len(q) == 20, 'M27 population')
    risk = {k: matrix(x, q) for k, x in scores.items()}
    panels = {}
    masks = dict(all=np.ones_like(linked), remote=~linked)
    masks.update({f'fold{k}': fold == k for k in judge.FOLDS})
    for name, keep in masks.items():
        old = ref['panels'][name]
        use = keep[i]
        pairs = ev.compare(scores, group, labels, swap, clean & keep[h])
        original = ev.compare(scores, group, labels, swap, clean & keep[h] & (a == 0))
        requests = ev.requests(keep, labels, actual, selected, edges, orders)
        panel = dict(n=pairs['n'], original=original['n'], actual=requests['actual'],
                     joint_events=len(np.unique(group[i[use]])),
                     joint_components=len(np.unique(component[i[use]])),
                     matched_events=len(np.unique(group[i[use & equal]])))
        check(all(old[k] == val for k, val in panel.items()), 'M27 panel '+name)
        panel['requests'] = {k: requests[k] for k in ('n', 'danger', 'free', 'contact')}
        panel['methods'] = {}
        for key, score in scores.items():
            counts = pairs['methods'][key]
            raw = original['methods'][key]
            row = dict(win=counts['win'], tie=counts['tie'], original_win=raw['win'],
                       joint=order.joint(score, q[use]), matched=order.joint(score, q[use & equal]),
                       budget=requests['ranked'][key])
            if key in controls:
                check(row == old['rows'][key], f'M27 replay {name} {key}')
            row['joint'].update(intersection(risk[key], q, use, group, component))
            row.update(loss=counts['loss'], original_tie=raw['tie'], original_loss=raw['loss'],
                       alternatives=judge.compare(equal_pairs, score, keep))
            panel['methods'][key] = row
        panels[name] = panel
    return dict(panels=panels, crossed=crossed, event=group[i].tolist(), component=component[i].tolist(),
                fold=fold[i].tolist(), remote=(~linked[i]).tolist(),
                risk={k: x.tolist() for k, x in risk.items()}, boundaries=edges,
                selected_ids={k: ids[mask].tolist() for k, mask in selected.items()},
                controls=list(controls))


def main(out, learn, fit, owners, model, report):
    pins, methods, ref = receipts(out, learn, fit, owners, model, report)
    with np.load(learn/'cases.npz') as pred, np.load(fit/'cases.npz') as f, \
            np.load(owners/'cases.npz') as o, np.load(model/'cases.npz') as m:
        results = evaluate(pred, f, o, m, methods, ref)
    with (out/'done.json').open('x') as fp:
        json.dump(dict(**pins, script=digest(Path(__file__)), data=judge.wide.DATA,
                       methods=methods, **results,
                       scope='Development raw scores only. No action executed or permitted. '
                       'M27 crossed [i,j,A,B,equal length], risk [iA,iB,jA,jB]. '
                       'Both diagonals dangerous. Strict four-way intersection accepted indices '
                       'are zero-based in crossed. Events and components list unique accepted IDs. '
                       'All pairs exclude actions with fixed penetration anywhere in their event. '
                       'Legal includes CONTACT. Alternatives compare active vs legal within history, '
                       'dispatch >=2, lengths rounded to five decimals, displacement difference '
                       '>=0.001m, irrespective of alarms. Request rankings use the full-fold M23 HY '
                       'alarm count and M26 tie order. Remote slices the same selections.'),
                  fp, separators=(',', ':'), allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
