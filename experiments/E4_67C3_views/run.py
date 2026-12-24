"""C3. Seal complete predictions before any development depth is joined."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.geometry import addresses
from experiments.E4_67C2_local.run import check, sha, read, query
from experiments.E4_67C3_views.pairs import slots
from experiments.E4_67C3_views.model import (
    SIM, METHODS, inputs, load_x, train_model, project, vectors, adjust, route, transport)


def infer(x, obs, baseline, model, truth=None):
    v = vectors(x, model)
    poses, k = obs['poses'], obs['K']
    n = len(poses)
    prob = baseline['CG']
    updates = {m: np.zeros((n*390, 80)) for m in SIM}
    views = np.zeros(n*390, int)
    audit, top = [], []
    for p, (i, j) in enumerate(slots(n)):
        r = slice(i*390, (i+1)*390)
        rel = np.linalg.inv(poses[j]) @ poses[i]
        cell, rot, valid = project(k, rel)
        cand, size, ranks, choose = route(cell, rot, valid, prob[r])
        target = truth[p] if truth is not None else None
        score, align = transport(i, j, v, cell, cand, size, ranks, choose, target)
        top.append(np.stack([ranks[m] for m in METHODS]))
        for m in score:
            updates[m][r] += score[m]
        views[r] += 1
        if target is not None:
            ok = np.flatnonzero(target >= 0)
            audit.append(dict(source=i, target=j, index=ok, dest=target[ok],
                              metres=float(np.linalg.norm(rel[:3, 3])),
                              size=size[ok], covered=cand[ok, target[ok]], align=align))
    check(n in (3, 7) and np.all(views >= 0), 'slot count')
    weights, _ = addresses(k, poses, obs['moves'])
    output = {'links': np.stack(top).astype(np.int16)}
    for m in ('CG', 'baseH')+SIM:
        if m in ('CG', 'baseH'):
            key = 'CG' if m == 'CG' else 'H'
            a = baseline[key]
        else:
            a = adjust(prob, updates[m]/np.maximum(views[:, None], 1))
        s, l = query(a, weights)
        if m in ('CG', 'baseH'):
            check(np.array_equal(s, baseline[key+'_score']) and
                  np.array_equal(l, baseline[key+'_loc']), 'C2 replay')
        output[m+'_score'], output[m+'_loc'] = s, l
    return output, audit


def main(out, feat, geom, fit, train_pairs):
    fi, gi, pi, train, dev = inputs(feat, geom, fit)
    model = train_model(train_pairs, feat, geom, fi, gi, train)
    with (out/'model.npz').open('xb') as f:
        np.savez(f, **model)
    pin = dict(model=sha(out/'model.npz'), train=sha(train_pairs/'index.json'), predictions={})
    for i in dev:
        x, obs = load_x(i, feat, geom, fi, gi)
        baseline = read(fit, i+'.npz', pi['predictions'][i])
        output, _ = infer(x, obs, baseline, model)
        path = out/(i+'.npz')
        with path.open('xb') as f:
            np.savez(f, **output)
        pin['predictions'][i] = sha(path)
        print('sealed', i, flush=True)
    (out/'index.json').write_text(json.dumps(pin))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
