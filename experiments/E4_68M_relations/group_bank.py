"""M50. Rebuild the matching distribution for each outer training split.
OUT DATA M35FIT REFERENCE IDENTITY CAP B1 B2 B9 B10. No outcome arrays.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import aligned_consequence as al, action_contrast as ac
from .leverage import SEEDS, check, digest, load, pinned, seal
from .signature_targets import save


def roster(folds):
    """One untouched prediction per history and one replay per training history/fold."""
    check(folds.shape == (162,) and set(folds[:39]) == set(range(4))
          and np.isin(folds, range(4)).all(), 'fold roster')
    return np.array([(i, k) for i, fold in enumerate(folds)
                     for k in (range(4) if i < 39 else [fold])])


def expectation(obs, arm, theta):
    x = al.features(obs, arm).double()
    p = al.transfer.rf.normalise(x @ theta, obs.visibility[0])
    d = (p[..., None]*obs.offset[0]).sum(-2)
    look = al.density.visual(obs, np.arange(1), arm)[0]
    sim = (p[:2, ..., None]*look[:2]).sum(-2)
    return d, p.square().sum(-1), sim


@torch.no_grad()
def main(out, data, fit, ref, identity, cap, *batches):
    ids, public = al.c.ir.public_inputs(data)
    check(np.array_equal(ids[:39], np.arange(39)), 'prefix')
    dev = al.c.ir.tr.base.setup()
    check(pinned(out, identity) == al.transfer.PINS['identity'], 'identity')
    meta = json.loads((identity/'done.json').read_bytes())
    weights = json.loads((fit/'done.json').read_bytes())
    pins = [digest(cap/'done.json'), *(pinned(out, d) for d in batches)]
    check(pins == weights['captures'], 'capture identity')
    with load(out, ref, al.c.ir.PINS['fit']) as z, load(out, fit, ac.OLDFIT) as old:
        fold = z['fold'][ids]
        check(np.array_equal(ids, old['ids']) and np.array_equal(fold, old['fold'])
              and np.array_equal(np.flatnonzero(z['eligible']), ids), 'inference rows')
        prior = np.stack([z[f'source_{s}'][ids] for s in SEEDS], 1)
        valid = z['valid_site'][ids]
        native = {arm: old[arm+'_joint'] for arm in al.ARMS}
    index = roster(fold)
    models, params = {}, {}
    for k in range(4):
        tr, te = (np.flatnonzero(use) for use in [fold[:39] != k, fold[:39] == k])
        name = f'weights_{k}.npz'
        check(digest(fit/name) == weights['files'][name], 'motion weights')
        with np.load(fit/name) as w:
            check(np.array_equal(w['tr'], tr) and np.array_equal(w['te'], te)
                  and np.array_equal(w['inference'], np.flatnonzero(fold == k)), 'checkpoint fold')
            for arm in al.ARMS:
                params[k, arm] = torch.as_tensor(w[arm+'_joint'], device=dev)
        models[k] = [al.transfer.sf.recover(identity, meta, seed, k, 'geometry', tr, te, dev)
                     for seed in SEEDS]
    arrays = dict(index=index, ids=ids, fold=fold, valid=valid)
    fields = {}
    source = np.empty((len(index), *prior.shape[1:]), dtype=prior.dtype)
    seen = np.zeros(len(index), int)
    for rows in al.transfer.batches_for(fold, np.ones(len(fold), bool)):
        sub = {k: x[ids[rows]] for k, x in public.items()}
        bank = al.transfer.sf.tb.build(dict(sub, valid=sub['z'] > 0), dev)
        for k in (range(4) if rows[0] < 39 else np.unique(fold[rows])):
            take = np.flatnonzero(np.isin(index[:, 0], rows) & (index[:, 1] == k))
            check(np.array_equal(index[take, 0], rows), 'batch mismatch')
            source[take] = torch.stack([net(None, bank)[0].sigmoid()
                                        for net in models[k]], 1).cpu().numpy()
            seen[take] += 1
    check((seen == 1).all(), 'prior roster')
    arrays['source'] = source
    for i, (h, raw) in enumerate(al.c.ir.stream(ids, (cap, *batches))):
        check(ids[i] == h, 'stream order')
        bank, obs = al.inputs(public, raw, h, dev)
        ok = bank.valid[0] & obs.visibility[0].any(-1).all(0)
        check(np.array_equal(ok.cpu().numpy(), valid[i]), 'coverage')
        for _, k in index[index[:, 0] == i]:
            row = {}
            for arm in al.ARMS:
                for key, v in zip(('offset', 'concentration', 'appearance'),
                                  expectation(obs, arm, params[k, arm]), strict=True):
                    row[arm+'_'+key] = v if key != 'offset' else v.float()
            for key, value in row.items():
                fields.setdefault(key, []).append(value.cpu().numpy())
        if i % 10 == 0:
            print('history', i+1, flush=True)
    arrays.update({k: np.stack(rows) for k, rows in fields.items()})
    test = index[:, 1] == fold[index[:, 0]]
    check(np.array_equal(index[test, 0], np.arange(len(ids))) and
          all(np.isfinite(x).all() for x in arrays.values()), 'bank validation')
    drift = {arm: float(np.abs(arrays[arm+'_offset'][test]-native[arm]).max()) for arm in al.ARMS}
    drift['prior'] = float(np.abs(arrays['source'][test]-prior).max())
    check(max(drift.values()) <= 1.e-6, 'bank drift '+str(drift))
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha}, script=digest(Path(__file__)), fit=ac.OLDFIT,
         reference=al.c.ir.PINS['fit'], identity=al.transfer.PINS['identity'], captures=pins,
         rows=len(index), drift=drift, max_allocated=torch.cuda.max_memory_allocated(),
         scope='No outcomes. Same-fold frozen upstream for all training rows. '
               'All stored predictions from fresh computation, check support and alarms before training.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
