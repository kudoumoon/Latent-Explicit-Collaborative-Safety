"""Offline scores, stratified by V3 state. No outcomes enter the forecast."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_68A_relation import contrast
from wms.safemove import require
from . import dispatch, train


def metrics(row, truth, allowed, ids, counts, pairs):
    y = truth == 'PENETRATION'
    p = row['risk']
    pred = p >= .5
    site = row['site'].argmax(-1)
    selected = (*np.indices(y.shape), site)
    hit = counts[selected] > 0
    risk = (p-y)**2
    first = y & ~np.concatenate([np.zeros_like(y[..., :1]), y[..., :-1]], -1)
    first_alarm = pred & ~np.concatenate([np.zeros_like(y[..., :1]), pred[..., :-1]], -1)
    x = dict(n=y.size, brier=float(risk.mean()), miss=int((y & ~pred).sum()),
             miss_permit=int((allowed & y & ~pred).sum()), hit_permit=int((allowed & hit).sum()),
             first_hit=int(hit.sum()), missed_but_hit=int((hit & ~pred).sum()),
             free=int(((truth == 'FREE') & pred).sum()), contact=int(((truth == 'CONTACT') & pred).sum()),
             first_dangers=int(first.sum()), first_correct=int((first & first_alarm).sum()),
             brier_permit=float(risk[allowed].mean()), family_brier=risk.reshape(6, -1).mean(1).tolist(),
             misses_by_family=(allowed & y & ~pred).reshape(6, -1).sum(1).tolist())
    for kind, keys in pairs.items():
        winners = [(p[a] > p[b], pred[a] and not pred[b], hit[a] and p[a] > p[b]) for a, b in keys]
        x[kind] = dict(zip(('rank', 'both', 'hit_rank'), np.sum(winners, 0).tolist()))
    return x, ids[np.arange(168)[:, None, None], np.arange(2)[None, :, None], site], counts[selected]


def main(out, root, cache, seg, labels, *pairs):
    models, pins = dispatch.load(root, pairs)
    panel, _ = dispatch.r.controls(cache, seg)
    ids = panel['ids']
    x = train.a.physical(seg, ids)
    target = train.b.supplemental(labels, ids)
    require(np.array_equal(panel['base'], target['base']), 'baseline drift')
    y, keys = contrast.validate(ids, x['counts'], target['truth'])
    summary, lines = {}, []
    permit = target['base'] == 'PASS'
    for name, row in models.items():
        score, tile, n = metrics(row, y, permit, ids, x['counts'], keys)
        p = row['risk']
        base = models['split'+name[-4:]]['risk']
        new = (p >= .5) & (base < .5) & (y == 'PENETRATION')
        old = (base >= .5) & (p < .5) & (y == 'PENETRATION')
        score['rescued_vs_B'] = [int((new & mask).sum()) for mask in (permit, ~permit)]
        score['lost_vs_B'] = [int((old & mask).sum()) for mask in (permit, ~permit)]
        summary[name] = score
        for i, s, j in np.ndindex(y.shape):
            idx = (i, s, j)
            lines.append(dict(model=name, history=i, side=s, prefix=j, truth=y[idx],
                              V3=target['base'][idx], risk=p[idx], tile=tile[idx], points=n[idx]))
    files = {'actions.csv': contrast.write(out/'actions.csv', lines)}
    print(dump(out/'done.json', dict(script=digest(__file__), models=pins, files=files,
          summary=dump(out/'summary.json', summary))), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]), *sys.argv[6:])
