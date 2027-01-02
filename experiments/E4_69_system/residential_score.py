"""Offline grading after predictions are sealed. No feedback into training."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from .core import require
from .residential import archive, MODES


def quota(y, score, fold, rate):
    seats, hits = 0, 0.
    for f in np.unique(fold):
        s, a = score[fold == f], y[fold == f]
        n = int(np.ceil(rate*len(s)))
        cut = np.sort(s)[-n]
        tied = s == cut
        hits += a[s > cut].sum() + a[tied].mean()*(n-(s > cut).sum())
        seats += n
    return [seats, float(hits)]


def metrics(y, contact, score, fold, flag=None):
    require(y.dtype == contact.dtype == bool and not (contact & y).any()
            and np.isfinite(score).all() and (score >= 0).all() and (score <= 1).all()
            and y.shape == score.shape == fold.shape == contact.shape, 'score domain')
    alarm = score >= .5 if flag is None else flag
    return dict(n=y.size, danger=int(y.sum()), contact=int(contact.sum()),
                free=int((~contact & ~y).sum()), miss=int((~alarm & y).sum()),
                free_fp=int((alarm & ~contact & ~y).sum()), contact_fp=int((alarm & contact).sum()),
                brier=float(np.mean((score-y)**2)),
                auc=float(roc_auc_score(y, score)) if y.any() and not y.all() else None,
                budget={p: quota(y, score, fold, p/100) for p in (10, 25, 50)})


def paired(y, new, old, groups):
    _, ix = np.unique(groups, return_inverse=True)
    delta = (new-y)**2-(old-y)**2
    num, count = np.bincount(ix, weights=delta), np.bincount(ix)
    boot = np.random.default_rng(6909).integers(len(num), size=(2000, len(num)))
    diff = num[boot].sum(1)/count[boot].sum(1)
    gain, loss = (new >= .5) & (old < .5), (new < .5) & (old >= .5)
    return dict(groups=len(num), added_tp=int((gain & y).sum()), lost_tp=int((loss & y).sum()),
                added_fp=int((gain & ~y).sum()), lost_fp=int((loss & ~y).sum()),
                brier_change=float(delta.mean()), interval=np.quantile(diff,[.025,.975]).tolist())


def score(out, train, m, k):
    a = archive(Path((m/'m68expand1'/'run').read_text().strip())/'data/targets.npz',
                'c56ef129942659a4ccdebff15a226fe5ff63da4257d389ce3fe477be2ffb7dc1')
    b = archive(Path((k/'e469origscore1'/'run').read_text().strip())/'before.npz',
                '3cf21f5741a5398770d2bf8a9fb7cff4c7ff3e57bbd3c72bd4ce6e292e8fd4e8')
    pred = archive(train/'sealed.npz',
                   '4186bb15f420b51be03b1aa123cf972fa0a2e70a2b732798789a6357fa8c88e0')
    y, contact = a['y'], a['contact']
    ids = b['ids']
    require(y.shape == (195,34) and len(np.unique(ids)) == len(ids) == 162, 'census')
    common = np.isin(np.arange(len(y)), ids)
    fold = np.broadcast_to(pred['fold'][:, None], y.shape)
    groups = np.broadcast_to(a['component'][:, None], y.shape)
    require(all(len(np.unique(fold[groups == g])) == 1 for g in np.unique(groups)), 'group')
    cols = np.arange(34)
    report = {}
    for subset, rows in [('all', np.ones(len(y), bool)), ('matched', common), ('missing', ~common)]:
        arms = {mode: pred[mode] for mode in MODES}
        if subset == 'matched':
            arms.update({arm: b[arm+'_score'] for arm in ('hy','geometry','shifted')})
        for name, col in [('original', cols == 0), ('stop', cols == 1), ('expanded', cols > 1)]:
            mask = rows[:, None] & col
            q, c, f = y[mask], contact[mask], fold[mask]
            result = {arm: metrics(q,c,s[mask],f) for arm, s in arms.items()}
            if subset == 'matched':
                for arm in ('hy','geometry','shifted'):
                    require(np.isin(b[arm][mask], [0,1]).all(), 'missing alarm')
                    result[arm+'_union_counts'] = {key: value for key, value in
                        metrics(q,c,arms[arm][mask],f,b[arm][mask].astype(bool)).items()
                        if key in ('miss','free_fp','contact_fp')}
            result['directed_relative_to'] = {
                arm: paired(q, arms['directed'][mask], s[mask], groups[mask])
                for arm, s in arms.items() if arm != 'directed'}
            report[subset+'_'+name] = result
    with (out/'cases.npz').open('xb') as file:
        np.savez(file, **pred, **a, matched=common, **{key:b[key] for key in
                 ('v3','hy','geometry','shifted','hy_score','geometry_score','shifted_score')})
    with (out/'summary.json').open('x') as file:
        json.dump(report, file, indent=2, allow_nan=False)


if __name__ == '__main__':
    score(*map(Path, sys.argv[1:]))
