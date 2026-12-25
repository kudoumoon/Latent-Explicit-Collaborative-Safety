"""Frozen, label-blind registration audit. Never mutate the source archives."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C4_safety.run import standard, raw, inputs, predict, read, sha, check

C4 = '5da9a781466bbe9a3d94778639a36def2ccdaae4c5cbb2a72f1e0d9ad441f091'
ARMS = ('joint', 'risk')
ROLLS = tuple(f'roll{k:02}' for k in range(1, 26))
USE = np.arange(34) != 1


def transform(x, template):
    """x is projected H alone. No geometry, masks or action labels."""
    check(x.shape == template.shape and x.shape[1:] == (15, 26, 8), 'shape')
    slot = x.mean((1, 2), keepdims=True)
    row, col = x.mean(2, keepdims=True), x.mean(1, keepdims=True)
    for name, value in [('zero', 0.), ('scalar', x.mean()), ('global', slot.mean(0)),
                        ('slot', slot), ('row', row), ('axis', row+col-slot),
                        ('template', slot+template), ('static', slot+(x-slot).mean(0)),
                        ('full', x)]:
        yield name, np.broadcast_to(value, x.shape).reshape(-1, 8)
    for k, name in enumerate(ROLLS, 1):
        yield name, np.roll(x, k, axis=2).reshape(-1, 8)


def template_mean(by_group):
    check(bool(by_group), 'no train template')
    return np.mean([np.mean(by_group[g], axis=0) for g in sorted(by_group)], axis=0)


def projection(h, head):
    return (h @ head['H']).reshape(-1, 15, 26, 8)


def templates(keys, fi, gi, feat, model, heads):
    bins = defaultdict(lambda: defaultdict(list))
    for step, i in enumerate(keys, 1):
        f = feat/(i+'.npz')
        check(sha(f) == fi[i]['sha'] and gi[i]['split'] == 'train', 'source')
        with np.load(f, allow_pickle=False) as v:
            h = (v['H']-model['H_mu'])/model['H_scale']
        for arm in ARMS:
            x = projection(h, heads[arm])
            check(len(x) == fi[i]['slots'], 'slot length')
            bins[arm, len(x)][gi[i]['group']].append(x-x.mean((1, 2), keepdims=True))
        print('template', step, flush=True)
    return {k: template_mean(v) for k, v in bins.items()}


def replay(table, m, logit, scores):
    np.testing.assert_allclose(logit, table[m], atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(scores, table[m+'_source'], atol=1e-11, rtol=1e-11)


def record(logit, scores):
    check(np.isfinite(logit[USE]).all() and np.isnan(logit[1]), 'logits')
    best = scores.argmax(1)
    check(np.isfinite(scores[np.arange(34), best][USE]).all(), 'top')
    best[1] = -1
    return dict(logit=[float(v) if j != 1 else None for j, v in enumerate(logit)],
                top=best.tolist())


def one(x, z, heads, templ, frozen):
    logs = {}
    for arm in ARMS:
        head = heads[arm]
        h = projection(z['H'], head)
        w = dict(head, H=np.eye(8))
        for method, a in transform(h, templ[arm, len(h)]):
            l, s = predict(w, dict(H=a, G=z['G']), x['d'], x['cmd'])
            if method == 'full':
                replay(frozen, arm, l, s)
            elif method == 'zero':
                zero, source = l, s
            elif method == 'scalar':
                np.testing.assert_allclose(l, zero+h.mean(), atol=1e-11, rtol=1e-11)
                np.testing.assert_allclose(s, source+h.mean(), atol=1e-11, rtol=1e-11)
                l, s = zero+h.mean(), source+h.mean()
            logs[arm+'/'+method] = record(l, s)
    l, s = predict(heads['geometry'], z, x['d'], x['cmd'])
    replay(frozen, 'geometry', l, s)
    logs['geometry'] = record(l, s)
    return logs


def main(out, feat, geom, fit, job):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'cpu-only')
    fi, gi, _, train, dev = inputs(feat, geom, fit)
    check(sha(job/'index.json') == C4 and (job/'exit').read_text().strip() == '0', 'C4')
    ix = json.loads((job/'index.json').read_bytes())
    model = read(job, 'fitted.npz', ix['model'])
    heads = {m: {k.split('__')[1]: v for k, v in model.items() if k.startswith(m+'__')}
             for m in (*ARMS, 'geometry')}
    templ = templates(train, fi, gi, feat, model, heads)
    check(set(dev) == set(ix['predictions']), 'scope')
    files = {}
    for step, i in enumerate(dev, 1):
        x = raw(i, feat, geom, fi, gi)
        frozen = read(job, i+'.npz', ix['predictions'][i])
        data = one(x, standard(x, model), heads, templ, frozen)
        target = out/(i+'.json')
        with target.open('x') as stream:
            json.dump(data, stream, allow_nan=False)
        files[i] = sha(target)
        print('sealed', step, flush=True)
    with (out/'index.json').open('x') as stream:
        json.dump(dict(files=files, model=ix['model'], c4=C4), stream)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
