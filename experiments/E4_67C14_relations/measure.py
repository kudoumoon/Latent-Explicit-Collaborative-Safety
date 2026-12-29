"""C14-C3. Actor-proxy errors after sealing predictions. No action scores."""
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from experiments.E4_67C13_applicability import scoring as s
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C11_value.ray_extract import _npz
from . import transport as tr
from .affinity import METHODS


def population(bridge):
    r = _npz(bridge/'roster.npz', check(bridge, s.D3)['roster'],
             ('actions', 'scenes', 'groups', 'donors'))
    g = r['groups']
    units = np.empty(len(g)*3, int)
    units[g] = np.arange(len(units)).reshape(-1, 3)
    return units, r['scenes'][g[:, 0]], r['actions']


def metric(x, mask, unit, scene):
    i, j = np.nonzero(mask)
    if not len(i):
        return dict(n=0)
    picked = x[i, j]
    require(np.isfinite(picked).all(), 'non-finite eligible measurement')
    keys, y = s.by_scene([picked], unit[i], scene)
    result = dict(n=len(i), histories=len(set(i)), groups=len(set(unit[i]//3)),
                  scenes=len(keys), mean=float(picked.mean()), macro=float(y.mean()))
    if len(keys) > 1:
        z = s.leave(y[:, 0])
        result['leave'] = [float(z.min()), float(z.max())]
    return result


def errors(truth, estimate):
    residual = estimate-truth
    dist = np.linalg.norm(residual, axis=-1)
    future = np.linalg.norm(residual[:, :, 1:]-residual[:, :, :1], axis=-1)
    return dict(query=dist[:, :, 0], arrival=dist[:, :, 3:].mean(2),
                late=future[:, :, 2:].mean(2), early=future[:, :, :2].mean(2),
                one=future[:, :, -1])


def main(out, prediction, pin, bank, target, bridge):
    meta = check(prediction, pin)
    require(meta['train'] == tr.A and meta['folds'] == tr.MARGIN, 'C2 registration')
    preds = _npz(prediction/'pred.npz', meta['pred'], METHODS)
    x = tr.read_bank(bank, meta['bank'])
    train = tr.select(target, 'train', x['id'][:231])
    x = {k: v[231:] for k, v in x.items()}
    dev = tr.select(target, 'dev', x['id'])
    unit, scene, actions = population(bridge)
    require(np.array_equal(x['valid'], dev['valid']) and np.array_equal(x['actions'], actions),
            'scoring register')
    truth = dev['targets']
    role = dev['role']
    pos = role >= 0
    motions = {k: v[231:, :, :10].reshape(90, 144, 5, 2) for k, v in preds.items()}
    motions.update(zero=np.zeros_like(truth), cv=x['cv'], quad=x['quad'])
    ok = {k: pos.copy() for k in motions}
    for col, k in enumerate(('cv', 'quad')):
        ok[k] &= x['support'][:, :, col] == 1
    complete = ok['cv'] & ok['quad']
    masks = dict(all=pos, common=complete, primary=role == 0, secondary=role == 1,
                 corroborated=pos & (dev['triad'] > 0), strict=pos & (dev['triad'] == 2),
                 early_slot=pos & (x['id'] < 6*1560), late_slot=pos & (x['id'] >= 6*1560))
    diffs = {k: errors(truth, v) for k, v in motions.items()}
    table = {}
    for tag, zone in masks.items():
        table[tag] = {}
        for k, err in diffs.items():
            use = zone & ok[k]
            scores = {m: metric(v, use, unit, scene) for m, v in err.items()}
            scores['H_minus'] = {m: metric(diffs['H'][m]-v, use, unit, scene)
                                 for m, v in err.items()}
            table[tag][k] = scores
    aux = {k: metric((v[231:, :, 10]-pos)**2, x['valid'], unit, scene)
           for k, v in preds.items()}
    detail = dict(train_valid=int(train['valid'].sum()), train_proxy=int((train['role']>=0).sum()),
                  valid=int(x['valid'].sum()), zero_score=int((x['score'] == 0).sum()),
                  eligible=int(pos.sum()), common=int(complete.sum()))
    summary = dict(errors=table, proxy_mse=aux, population=detail)
    with (out/'error.npz').open('xb') as f:
        np.savez(f, **{k+'_'+m: v for k, r in diffs.items() for m, v in r.items()},
                 **{'mask_'+k: v for k, v in ok.items()})
    dump(out/'done.json', dict(fit=pin, bridge=s.D3, error=digest(out/'error.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*(v if j == 2 else Path(v) for j, v in enumerate(sys.argv[1:])))
