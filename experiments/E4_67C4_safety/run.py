"""Fit C4 once on train, write scores for all development histories without labels."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.run import check, read, sha
from experiments.E4_67C3_views.model import inputs, links, load_x, slots
from experiments.E4_67C4_safety.head import FIT, features, weights, normalized, fit_model, design, predict


def correspondence(train, rows, folder, groups):
    check(sha(folder/'index.json') ==
          '6251c9b9dd1ef48f561358a7b1e283f5c374b980cb4557beae1a8a97b3a654fa', 'C3 train')
    table = json.loads((folder/'index.json').read_bytes())
    src, dst, ns = [], [], []
    base = 0
    for i, r in zip(train, rows, strict=True):
        m = links(folder, i, table)
        row, u = np.nonzero(m >= 0)
        a, b = np.asarray(slots(len(r['G'])//390))[row].T
        src.append(base+a*390+u)
        dst.append(base+b*390+m[row, u])
        ns.append(len(u))
        base += len(r['G'])
    check(sum(ns) == 46362, 'alignment')
    return tuple(torch.from_numpy(v) for v in (np.concatenate(src), np.concatenate(dst),
                                                weights(groups, ns)))


def raw(i, feat, geom, fi, gi):
    x, g = load_x(i, feat, geom, fi, gi)
    d, camera, cmd = features(g)
    return dict(H=x['H'], V=x['V'], G=camera, d=d, cmd=cmd)


def standard(r, norm):
    return {k: (r[k]-norm[k+'_mu'])/norm[k+'_scale'] for k in ('H', 'V', 'G')}


def main(out, feat, geom, fit, folder):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fi, gi, _, train, dev = inputs(feat, geom, fit)
    groups = [gi[i]['group'] for i in train]
    rows = []
    for i in train:
        r = raw(i, feat, geom, fi, gi)
        r['y'] = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        rows.append(r)
        print('loaded', i, flush=True)
    pairs = correspondence(train, rows, folder, groups)
    x = normalized(rows, groups)
    norm = {k: v.numpy() for k, v in x.items() if '_' in k}
    for r in rows:
        del r['H'], r['V']
    states, curves = {}, {}
    layouts = {h: design(rows, groups, h) for h in (False, True)}
    counts = {str(k): d['counts'] for k, d in layouts.items()}
    print('supervision', counts, flush=True)
    del rows
    for name in FIT:
        states[name], curves[name] = fit_model(name, x, layouts[name.endswith('_hold')], pairs)
        print(name, curves[name][-1], flush=True)
    with (out/'fitted.npz').open('xb') as f:
        np.savez(f, **norm, **{m+'__'+k: v for m, p in states.items() for k, v in p.items()})
    (out/'losses.json').write_text(json.dumps(curves, allow_nan=False))
    del x, layouts
    receipts = {}
    for i in dev:
        r = raw(i, feat, geom, fi, gi)
        v = standard(r, norm)
        result = dict(mask=r['d'].sum(2) > 0)
        for m, params in states.items():
            logits, scores = predict(params, v, r['d'], r['cmd'])
            result[m] = logits
            if m != 'command':
                result[m+'_source'] = scores
        path = out/(i+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f, **result)
        receipts[i] = sha(path)
        print('sealed', i, flush=True)
    (out/'index.json').write_text(json.dumps(dict(model=sha(out/'fitted.npz'), counts=counts,
                                                    predictions=receipts, names=FIT)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
