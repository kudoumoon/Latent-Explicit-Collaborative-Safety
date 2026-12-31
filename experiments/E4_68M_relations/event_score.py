"""M30. Score frozen development predictions. OUT TRAIN OWNER MODEL."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from . import cross_score as cs, leverage as lev


def compatible(source, interval, labels):
    """Intersect a closed first-penetration bracket with [0,.25], (.25,.5], (.5,1]."""
    y = labels['danger']
    check(source.shape == y.shape and interval.shape == (*y.shape, 2)
          and interval.dtype.kind == 'f' and np.isin(source, ('none', 'static', 'active')).all()
          and np.array_equal(source != 'none', y), 'first event owner')
    fixed, active = source == 'static', source == 'active'
    check(not (fixed & ~labels['fixed']).any() and not (active & ~labels['active']).any(),
          'first event inconsistent with full path')
    lo, hi = interval[..., 0], interval[..., 1]
    check(np.isnan(interval[~y]).all() and np.isfinite(interval[y]).all()
          and ((0 <= lo[y]) & (lo[y] <= hi[y]) & (hi[y] <= 1)).all(), 'first event bracket')
    slots = np.stack([lo <= .25, (hi > .25) & (lo <= .5), hi > .5], axis=-1)
    return np.concatenate([(~y)[..., None], fixed[..., None] & slots,
                           active[..., None] & slots], axis=-1)


def predictions(prob, valid):
    check(prob.shape == valid.shape and prob.dtype.kind == 'f' and np.isfinite(prob).all()
          and ((prob >= 0) & (prob <= 1)).all()
          and np.allclose(prob.sum(-1), 1., rtol=0, atol=1.e-7), 'invalid probabilities')
    p = prob.astype(float, copy=False)
    mass = (p*valid).sum(-1)
    check((mass > 0).all(), 'zero probability for compatible event')
    risk = 1.-p[..., 0]
    events = p[..., 1:]
    best = events.argmax(-1)
    ties = (events == events.max(-1, keepdims=True)).sum(-1) > 1
    correct = valid[..., 1:].reshape(*best.shape, 2, 3)
    source = np.take_along_axis(correct.any(-1), (best//3)[..., None], axis=-1)[..., 0]
    time = np.take_along_axis(correct.any(-2), (best % 3)[..., None], axis=-1)[..., 0]
    return dict(risk=risk, alarm=risk >= .5, loss=-np.log(mass), source=source,
                time=time, ties=ties, joint=source & time)


def counts(mask, labels):
    return {k: int((mask & labels[k]).sum()) for k in ('danger', 'free', 'contact')}


def alarms(mask, use, labels):
    c = counts(mask & use, labels)
    return dict(hit=c['danger'], miss=int((use & labels['danger'] & ~mask).sum()),
                false_free=c['free'], false_contact=c['contact'])


def metrics(use, labels, base, valid, pred):
    def first(mask):
        n = int(mask.sum())
        correct = {k: int(pred[k][mask].sum()) for k in ('source', 'time', 'joint', 'ties')}
        return dict(n=n, ambiguous=int((valid[mask].sum(-1) > 1).sum()), **correct,
                    joint_logloss=float(pred['loss'][mask].mean()) if n else None)

    alarm = pred['alarm']
    event = first(use & labels['danger'])
    by_source = dict(static=first(use & valid[..., 1:4].any(-1)),
                     active=first(use & valid[..., 4:].any(-1)))
    return dict(joint_logloss=float(pred['loss'][use].mean()),
                brier=float(np.square(pred['risk'][use]-labels['danger'][use]).mean()),
                first=dict(all=event, **by_source), native=alarms(alarm, use, labels),
                protected=alarms(base | alarm, use, labels),
                added=counts(use & alarm & ~base, labels), removed=counts(use & ~alarm & base, labels))


def changes(ids, labels, base, alarm):
    def members(mask):
        return {k: ids[mask[:, 0] & labels[k][:, 0]].tolist() for k in ('danger', 'free', 'contact')}
    return dict(added=members(alarm & ~base), removed=members(base & ~alarm))


def ranking(scores, keep, group, component, labels, swaps, alternatives, crossed):
    """Reuse M28 comparisons, including all ties and overlapping endpoints."""
    h, _, a, clean = swaps
    pair = clean & keep[h]
    use = keep[crossed[:, 0]]
    joint = {}
    for key, score in scores.items():
        values = cs.matrix(score, crossed)
        row = cs.order.joint(score, crossed[use])
        winners = cs.intersection(values, crossed, use, group, component)
        joint[key] = dict(**row, four=winners['four'], events=winners['events'],
                          components=winners['components'])
    return dict(history=cs.ev.compare(scores, group, labels, swaps, pair),
                original=cs.ev.compare(scores, group, labels, swaps, pair & (a == 0)),
                alternatives={k: cs.judge.compare(alternatives, v, keep) for k, v in scores.items()},
                crossed=joint)


def evaluate(train, owner, model, methods):
    fields = {k: train[k] for k in ('action', 'group', 'ids', 'fold')}
    fields['length'] = np.linalg.norm(fields['action'].astype(float), axis=-1)
    ids, fold, linked, quiet, labels, action, length = cs.judge.align(fields, owner)
    group, component = fields['group'], owner['component']
    check((action[:, 1] == 0).all() and all(len(np.unique(fold[component == c])) == 1
          for c in np.unique(component)), 'STOP or component boundary')
    check(np.array_equal(ids, model['ids'])
          and all(model[k].shape == quiet.shape and np.isin(model[k], (0, 1)).all()
                  for k in ('hy', 'geometry'))
          and np.array_equal(quiet, (model['hy'] == 0) & (model['geometry'] == 0)), 'M23 panel')
    base = model['hy'].astype(bool)
    valid = compatible(owner['first_penetration'], owner['first_penetration_s'], labels)
    pred = {k: predictions(train[k], valid) for k in methods}
    scores = {k: v['risk'] for k, v in pred.items()}

    swaps = cs.ev.pairs(group, component, fold, linked, action, labels)
    alternatives = cs.alternatives(group, labels, action, length)
    _, crossed, _ = cs.order.cases(group, labels, length)
    masks = dict(all=np.ones_like(linked), remote=~linked)
    masks.update({f'fold{k}': fold == k for k in cs.judge.FOLDS})
    panels = {}
    original = np.arange(action.shape[1]) == 0
    for name, keep in masks.items():
        panel = dict(histories=int(keep.sum()), components=len(np.unique(component[keep])),
                     ranking=ranking(scores, keep, group, component, labels, swaps,
                                     alternatives, crossed))
        for part, cols in dict(all=np.ones_like(original), original=original, expanded=~original).items():
            use = keep[:, None] & cols
            rows = {k: metrics(use, labels, base, valid, v) for k, v in pred.items()}
            panel[part] = dict(n=int(use.sum()), **counts(use, labels),
                               m23_hy=alarms(base, use, labels), methods=rows)
        panels[name] = panel
    requests = {k: changes(ids, labels, base, v['alarm']) for k, v in pred.items()}
    return dict(panels=panels, original_changes=requests)


def main(out, train, owner, model):
    key = lev.pinned(out, train)
    meta = json.loads((train/'done.json').read_bytes())
    check(meta['owner'] == lev.OWNER and meta['script'] == digest(Path(__file__).with_name('event_fit.py')),
          'M30 training receipt')
    methods = meta['methods']
    check(isinstance(methods, list) and methods and all(isinstance(k, str) and k for k in methods)
          and len(set(methods)) == len(methods)
          and not set(methods).intersection(('ids', 'group', 'fold', 'action')), 'method roster')
    with lev.load(out, train, key) as p, lev.load(out, owner, lev.OWNER) as o, \
            lev.load(out, model, lev.fs.PINS['model']) as m:
        result = evaluate(p, o, m, methods)
    lev.seal(out, script=digest(Path(__file__)), train=key, owner=lev.OWNER,
             model=lev.fs.PINS['model'], methods=methods, **result,
             scope='Development only. Joint log loss uses the sum of compatible probabilities. '
                   'First counts on true penetrations use the largest of six event probabilities '
                   'even if no alarm, breaking ties in static then active, earliest slot order. '
                   'Time slots [0,.25], (.25,.5], (.5,1]. Brier and M28 rankings use 1-p_none. '
                   'Native alarms at >=.5. Added and removed compare native to actual M23 HY. '
                   'Protected is their union, so no M23 alarm can be lost. Original changes use '
                   'anonymous history IDs. No executed action or clearance decision.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
