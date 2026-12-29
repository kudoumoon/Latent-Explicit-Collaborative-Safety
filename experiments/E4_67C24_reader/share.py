"""C24-E. Independent unsupported-danger mass plus shared witness credit."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp
from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from . import multi, native, train

MODES = ('H', 'roll', 'B33', 'geo')


def mass_score(risk, z, mask):
    n = mask.sum(2)
    score = np.full_like(risk, np.nan)
    ok = n > 0
    evidence = logsumexp(np.where(mask[ok], z[ok], -np.inf), axis=-1)-np.log(n[ok])
    score[ok] = np.exp(evidence-np.logaddexp(0., risk[ok]))
    require(np.isfinite(score[ok]).all() and (score[ok] >= 0).all() and (score[ok] <= 1).all(),
            'witness mass')
    return score


def main(out, root, device, cache, pin):
    train.settings(device)
    tr, dev = multi.inputs(root, cache, pin)
    groups = np.arange(len(tr['keys']))[:, None]
    rows = np.arange(len(dev['keys']))
    pred = {k: dev[k] for k in (*multi.FIELDS, 'moves', 'mask')}
    trace = {}
    for arm in ('H', 'B33', 'geo'):
        model, trace[arm] = train.fit(out/(arm+'.pt'), tr, tr['y'], tr['proof'], groups, arm,
                                      device, 4, share=True)
        for key in (('H', 'roll') if arm == 'H' else (arm,)):
            r, z, idx, static = train.infer(model, dev, rows, 4, device, roll=key == 'roll')
            require(np.array_equal(idx, static), 'untrained conditional rerank')
            multi.check_order(idx, dev['mask'])
            pred['logit__'+key], pred['idx__'+key] = r, idx
            pred['site__'+key] = z
            pred['mass__'+key] = mass_score(r, z, dev['mask'])
            pred['paid__'+key] = multi.prior.schedule(pred['mass__'+key][..., None])[0][..., 0]
    path = out/'predictions.npz'
    sealed = multi.save(path, pred)
    print('sealed', sealed, flush=True)
    x = multi.read(path, sealed)
    y = multi.outcomes(root, x, MODES)
    s = multi.metrics(x, y, MODES)
    s['evidence_queue'] = {}
    for key in MODES:
        q = x['paid__'+key]
        block = y['labels'] == 'BLOCK'
        first = y['hit__'+key][..., 0]
        require(q.sum() == 92 and not q[:, 1].any(), 'budget')
        s['evidence_queue'][key] = dict(reads=int(q.sum()), queued_block=int((block & q).sum()),
            hits=int((q & first).sum()), silent=int((q & first & (y['risk__'+key] < .5)).sum()),
            vs_risk=multi.prior.paired(q & first, y['queue__'+key] & first, block, x['group']))
    receipt = dict(cache=pin, inputs=multi.INPUTS, training=dump(out/'training.json', trace),
                   predictions=sealed, script=digest(__file__), private=multi.save(out/'private.npz', y),
                   summary=dump(out/'summary.json', s), memory=train.memory(device))
    print('done', dump(out/'done.json', receipt), flush=True)


if __name__ == '__main__':
    dest, project, device, cache, pin = sys.argv[1:]
    main(Path(dest), Path(project), device, Path(cache), pin)
