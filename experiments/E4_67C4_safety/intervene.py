"""Paired one-block substitutions at the frozen head. No counterfactual world claims."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C4_safety.run import raw, standard, inputs, read, check, sha, predict, FIT
from experiments.E4_67C4A_audit.run import PAIRS, MIRRORS, quartet


def choose(count, different, cover, norm):
    other = (count.sum((0, 1)) == count[0, 0])
    ok = (cover[0] > 0) & (norm > 0)
    ix = np.flatnonzero(other & ok & different & (count[0, 0] > 0))
    if not len(ix):
        return []
    t = ix[count[0, 0, ix].argmax()]
    pool = np.flatnonzero(ok & (count.sum((0, 1)) == 0) & (np.arange(len(ok))//390 == t//390))
    if not len(pool):
        return [int(t)]
    cost = np.abs(np.log((1.+cover[:, pool])/(1.+cover[:, [t]]))).sum(0)
    cost += np.abs(np.log(norm[pool]/norm[t]))
    return [int(t), int(pool[cost.argmin()])]


def main(out, feat, geom, fit, job, al):
    check(sha(al/'pairs.json') == PAIRS, 'pairs')
    fi, gi, _, _, dev = inputs(feat, geom, fit)
    ix = json.loads((job/'index.json').read_bytes())
    model = read(job, 'fitted.npz', ix['model'])
    cases = []
    for k, pair in enumerate(json.loads((al/'pairs.json').read_bytes())):
        if pair['split'] != 'dev':
            continue
        ids = [f'{j:03d}' for j in pair['indices']]
        check(set(ids) <= set(dev), 'split')
        y = [read(geom, i+'.eval.npz', gi[i]['evaluation']) for i in ids]
        labels, count = [np.stack([v[key] for v in y]) for key in ('labels', 'count')]
        diff = np.isin(4*(1+np.arange(count.shape[2])//390), pair['diff']['depth_m'])
        for l, r in MIRRORS:
            for a, b in ((l, r), (r, l)):
                if not quartet(a, b, labels, count, diff)['eligible']:
                    continue
                order = [0, 1] if labels[0, a] == 'BLOCK' else [1, 0]
                rr = [raw(ids[t], feat, geom, fi, gi) for t in order]
                xx = [standard(v, model) for v in rr]
                sealed = [read(job, ids[t]+'.npz', ix['predictions'][ids[t]]) for t in order]
                cov = rr[0]['d'][[a, b]].sum(2)
                magnitude = np.linalg.norm(rr[0]['H']-rr[1]['H'], axis=1)
                c = count[order][:, [a, b]]
                selected = choose(c, diff, cov, magnitude)
                row = dict(pair=k, actions=[a, b], sources=[
                    dict(index=t, points=int(c[0, 0, t]), coverage=cov[:, t].tolist(),
                         norm=float(magnitude[t])) for t in selected], methods={})
                for name in FIT:
                    par = {s.split('__')[1]: v for s, v in model.items() if s.startswith(name+'__')}
                    base = []
                    for j in range(2):
                        p = predict(par, xx[j], rr[j]['d'], rr[j]['cmd'])[0]
                        np.testing.assert_allclose(p, sealed[j][name], atol=1e-12, rtol=1e-12)
                        base.append(p[[a, b]])
                    v = dict(logit=np.array(base).tolist(), prob=(1/(1+np.exp(-np.array(base)))).tolist())
                    if len(selected) == 2:
                        drops = []
                        for t in selected:
                            h = xx[0]['H'].copy()
                            h[t] = xx[1]['H'][t]
                            p = predict(par, dict(xx[0], H=h), rr[0]['d'], rr[0]['cmd'])[0]
                            drops.append((base[0]-p[[a, b]]).tolist())
                        v.update(drops=drops, delta=(drops[0][0]-drops[0][1])-(drops[1][0]-drops[1][1]))
                    row['methods'][name] = v
                cases.append(row)
    check(len(cases) == 3, 'A support')
    (out/'private.json').write_text(json.dumps(cases, allow_nan=False))
    for v in cases:
        v.pop('pair')
        for x in v['sources']:
            x.pop('index')
    (out/'summary.json').write_text(json.dumps(dict(model=ix['model'], cases=cases), allow_nan=False))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
