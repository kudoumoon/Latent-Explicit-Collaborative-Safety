"""Post-review descriptive recount on existing predictions. No fitted parameters."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def count(folder, target):
    def files(name):
        return folder/name/'files'
    joint = files('h68joint1')
    tiles = files('h68tiles1')
    check = files('h68selected1')
    src = json.loads((joint/'done.json').read_bytes())
    dest = json.loads((check/'done.json').read_bytes())
    physical = json.loads((tiles/'done.json').read_bytes())
    assert src['tiles'] == digest(tiles/'done.json')
    assert dest['trained'] == digest(joint/'done.json') and src['target'] == digest(target)
    with np.load(target) as data:
        y = data['y']
        h, a, t, p, outcome = data['future_noncenter'].T
    rows = np.isin(t, [36, 42, 48]) & (outcome == 1)
    report = {}
    for mode in ('geometry', 'point'):
        key = mode+'.npz'
        assert digest(joint/key) == src['files'][key] and digest(tiles/key) == physical['files'][key]
        with np.load(joint/key) as z:
            pred = {m: np.mean([z[f'{m}_{s}'] for s in src['seeds']], 0, dtype=float)
                    for m in ('reply', 'empty', 'wrong')}
        with np.load(tiles/key) as z:
            ids = z['ids']
            physical_first = np.logical_or.reduce([z[k][:, :, 0].reshape(39, 34, -1).any(-1)
                              for k in ('hit', 'refute', 'unknown', 'fresh_old', 'drop')])
        hit = np.zeros((39, 34, 4), bool)
        for j in range(4):
            b = rows & (p == ids[h, j])
            hit[h[b], a[b], j] = True
        useful = y & ~hit[..., 0] & hit[..., 1:].any(-1) & ~hit[..., 1:].all(-1)
        ref = dest['pools'][mode]
        assert useful.sum() == ref['discriminating']
        real = pred['reply']
        ranked = np.sort(real, axis=-1)
        margin = ranked[..., -1] - ranked[..., -2]
        def cohort(mask):
            result = dict(n=int(mask.sum()), nonempty=int((physical_first & mask).sum()),
                          median_margin=float(np.median(margin[mask])))
            for key in ('empty', 'wrong'):
                delta = (pred[key]-real)[mask]
                span = np.ptp(delta, axis=-1)
                switch = (pred[key].argmax(-1) != real.argmax(-1)) & mask
                result[key] = dict(changed=int(delta.any(-1).sum()),
                                   rank_invariant_bound=int((span < margin[mask]).sum()),
                                   switched=int(switch.sum()), max_span=float(span.max()))
            return result
        report[mode] = dict(eligible=cohort(useful), all=cohort(np.ones_like(useful)))
        for k in ('empty', 'wrong'):
            assert report[mode]['all'][k]['changed'] == ref['selected'][k]['score_affected']
            assert report[mode]['all'][k]['switched'] == ref['selected'][k]['switched']
    return report


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions must be enabled')
    print(json.dumps(count(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
