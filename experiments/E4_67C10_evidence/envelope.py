"""C10-G. Evaluate the sealed attainable-address relaxation and history dependence."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C9_motion.prepare import save, sha
from wms.safemove import require
from .field_eval import sealed, evidence, LIVE, pairs


def attainable(allowed, truth):
    require(allowed.dtype == truth.dtype == bool and allowed.shape == truth.shape, 'fields')
    found = truth.any(-1)
    possible = (truth & allowed).any(-1)
    return dict(with_support=int(found.sum()), ceiling=int(possible.sum()),
                impossible=int((found & ~possible).sum())), possible


def compare(hit, prior, address, ref, live):
    return dict(gained=int((live & hit & ~prior).sum()), lost=int((live & ~hit & prior).sum()),
                changed=int((live & (address != ref)).sum()))


def main(out, pred, score, *parts):
    from .separability import records
    forecasts, pins = sealed(pred, parts)
    p = json.loads((pred/'done.json').read_bytes())
    q = json.loads((score/'done.json').read_bytes())
    require(sha(pred/'envelope.npz') == p['envelope'] and sha(pred/'spread.json') == p['spread']
            and sha(score/'cases.npz') == q['cases'] and q['pred'] == sha(pred/'done.json'),
            'envelope integrity')
    with np.load(pred/'envelope.npz') as f:
        possible = np.unpackbits(f['possible'], axis=-1).astype(bool)
    with np.load(score/'cases.npz') as f:
        ix, scene, support = f['ix'], f['scene'], f['support']
    n = 18720
    mask = possible.reshape(-1, n)[ix]
    counts = evidence(records(parts), ix)
    require(np.array_equal(support, counts.any(-1)), 'support')
    summary, live_upper = attainable(mask, counts > 0)
    u, v, both, separate = dict(pairs(support, counts))['action']
    summary.update(singleton=int(((mask.sum(-1) == 1) & support).sum()),
                   mean_possible=float(mask.sum(-1)[support].mean()),
                   pair_ceiling=int((live_upper.ravel()[u] & live_upper.ravel()[v] & separate).sum()),
                   pairs=int(separate.sum()))
    test = {k: data.reshape(-1, 3)[ix] for k, data in forecasts.items()}
    live = np.broadcast_to(LIVE, ix.shape)
    prior = test['prior'][..., 0].astype(int)
    base = np.take_along_axis(counts, prior[..., None], axis=-1)[..., 0] > 0
    require(not ((prior != prior[:, :1]) & live).any(), 'prior depends on branch')
    no_map = test['prior'][..., 2] == 0
    summary.update(no_map=int((no_map & live).sum()), no_map_supported=int((no_map & support).sum()))
    tab = {}
    for name, a in test.items():
        addr = a[..., 0].astype(int)
        sel = np.take_along_axis(mask, addr[..., None], axis=-1)[..., 0]
        require(sel[live].all(), 'outside admissible relaxation')
        hit = np.take_along_axis(counts, addr[..., None], axis=-1)[..., 0] > 0
        change = compare(hit, base, addr, prior, live)
        change['hits'] = int(hit.sum())
        rows = []
        for s in np.unique(scene):
            if support[scene == s].any():
                delta = hit[scene == s].astype(int)-base[scene == s]
                rows.append(delta.sum()/support[scene == s].sum())
        change['scene_gain'] = float(np.mean(rows))
        change['scene_wins'] = int(np.sum(np.array(rows) > 0))
        change['scene_losses'] = int(np.sum(np.array(rows) < 0))
        if name.endswith('_template'):
            require(np.array_equal(addr, np.broadcast_to(addr[:, :1], addr.shape)),
                    'template depends on target history')
        tab[name] = change
    require(summary['with_support'] == 342 and summary['pairs'] == 202, 'coverage')
    save(out/'summary.json', dict(bounds=summary, methods=tab,
                                   spread=json.loads((pred/'spread.json').read_bytes())))
    with (out/'cases.npz').open('xb') as f:
        np.savez_compressed(f, attainable=live_upper, valid=mask.sum(-1), no_map=no_map, ix=ix)
    save(out/'done.json', dict(cases=sha(out/'cases.npz'), summary=sha(out/'summary.json'),
                              pred=sha(pred/'done.json'), score=sha(score/'done.json'), parts=pins))
    print(summary, flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
