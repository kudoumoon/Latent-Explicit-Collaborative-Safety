"""H5 post hoc. Advisory warning selection, no authorized action or new query."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68H_relations.ledger import coverage
from .fit import PUBLIC, TARGETS, digest, f, seal, write
from .motion import sigmoid
from .recount import ACTIONS

PRED = 'd2cbffb757bf44ca9fb819120dd406cdabd9afe95df3b37a7f2c7dc0a232210f'
FEATURES = '6e448efffcefdf92af270a6a818487af7f6aa79221d2b1a38759eb401f418f22'


def alerts(old, updated, conflict):
    f.check(old.shape == updated.shape == conflict.shape and conflict.dtype == bool
            and all(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
                    for p in (old, updated)), 'advisories')
    g, u = old >= .5, updated >= .5
    return dict(g4=g, free=u, protected=u | (g & conflict), union=u | g,
                switch=np.where(conflict, g, u), center=conflict, g4_or_center=g | conflict)


def same_count(conflict, disagree, ranking, by_history):
    """Analytical control only. Match the advisory count, never execute a queue."""
    shape = (-1, conflict.shape[1]) if by_history else (1, -1)
    mask = np.zeros_like(conflict)
    for c, d, rank, out in zip(*(x.reshape(shape) for x in
                               (conflict, disagree, ranking, mask)), strict=True):
        n = int((d & c).sum())
        idx = np.flatnonzero(d)
        out[idx[np.argsort(-rank[idx], kind='stable')[:n]]] = True
    f.check(not (mask & ~disagree).any() and mask.sum() == (disagree & conflict).sum(),
            'matched advisories')
    return mask


def stats(alarm, g, y, contact):
    free = ~y & ~contact
    return dict(alerts=int(alarm.sum()), missed=int((y & ~alarm).sum()),
                false_free=int((alarm & free).sum()), false_contact=int((alarm & contact).sum()),
                recovered=int((~g & alarm & y).sum()), new_miss=int((g & ~alarm & y).sum()),
                new_false=int((~g & alarm & ~y).sum()), cleared=int((g & ~alarm & ~y).sum()))


def main(out, public, update, target, judge):
    f.check(digest(public) == PUBLIC and digest(update/'pred.npz') == PRED
            and digest(update/'features.npz') == FEATURES, 'frozen forecasts')
    with np.load(public) as data:
        center = coverage(data).any(-1)
    with np.load(update/'pred.npz') as pred, np.load(update/'features.npz') as bank:
        old, updated = pred['g4'], pred['free']
        offset = bank['offset']
        f.check(np.array_equal(center, offset > 0.), 'static projection')
        masks = alerts(old, updated, center)
        masks['depth_motion'] = pred['static_free'] >= .5
        # Free-arm coefficients only, no paid correction.
        delta = np.log(updated/(1.-updated)) - np.log(old/(1.-old))
        broadcast = sigmoid(np.log(old/(1.-old)) + delta.mean(1, keepdims=True))
        masks['broadcast_protected'] = alerts(old, broadcast, center)['protected']
        masks['depth_protected'] = masks['depth_motion'] | center
        masks["free_or_center"] = masks["free"] | center
        for n in (1, 2):
            other = np.roll(delta.reshape(13, 3, 34), n, axis=1).reshape(old.shape)
            wrong = sigmoid(np.log(old/(1.-old)) + other)
            masks[f"wrong{n}"] = alerts(old, wrong, center)["protected"]
    g, u = masks['g4'], masks['free']
    disagree = g & ~u
    for scope in ('global', 'history'):
        for key, signal in [('old', old), ('new', updated), ('proximity', offset)]:
            keep = same_count(center, disagree, signal, scope == 'history')
            masks[scope+'_'+key] = u | keep
    for i in range(1, 34):
        masks['shift'+str(i)] = u | (g & np.roll(center, i, axis=1))
    pin = write(out, 'advisories.npz', **masks)

    f.check(digest(target) == TARGETS and digest(judge/'actions.csv') == ACTIONS, 'census')
    with np.load(target) as t:
        y, contact = t['y'], t['contact']
    f.check((int((disagree & y).sum()), int((disagree & ~y).sum())) == (7, 16),
            'prior crossing census')
    totals = {name: stats(p, g, y, contact) for name, p in masks.items()}
    kept = disagree & center
    choices = [dict(h=int(i), a=int(a), danger=bool(y[i, a]), contact=bool(contact[i, a]),
                    center=bool(center[i, a]), old=float(old[i, a]), free=float(updated[i, a]))
               for i, a in zip(*np.where(disagree), strict=True)]
    expected = sum(float(y[i, d].mean()*kept[i].sum())
                   for i, d in enumerate(disagree) if d.any())
    parents = {}
    for name in ('g4', 'free', 'protected', 'union', 'depth_motion', 'depth_protected'):
        parents[name] = []
        for i in range(13):
            m = np.arange(39)//3 == i
            parents[name].append(stats(masks[name][m], g[m], y[m], contact[m]))
    seal(out, predictions=PRED, features=FEATURES, public=PUBLIC, target=TARGETS, actions=ACTIONS,
         forecasts=pin, advisory_only=True, totals=totals, parents=parents, disagreements=choices,
         expected_recovered=dict(history=expected, pooled=float(y[disagree].mean()*kept.sum())))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
