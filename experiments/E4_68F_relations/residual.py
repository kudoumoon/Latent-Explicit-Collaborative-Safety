"""Frozen additive references in the same ensemble order as the trained sweep arms."""
import json
from pathlib import Path
import sys

import numpy as np

from .closest import measure
from .score import check, digest


def logit(p):
    check(((p > 0) & (p < 1)).all(), 'saturated probability')
    return np.log(p) - np.log1p(-p)


def average(logits):
    return logit(np.exp(-np.logaddexp(0., -logits)).mean(0))


def controls(g, original, trained):
    check(np.array_equal(g, np.repeat(g[::3], 3, axis=0)), 'cross-history geometry')
    delta = logit(trained) - g
    a, b, c = delta.shape
    mean_hist = delta.reshape(a, b//3, 3, c).mean(2).repeat(3, axis=1)
    return dict(frozen=average(logit(original)+g), trained=average(logit(trained)),
                constant_motion=average(g+delta.mean(-1, keepdims=True)),
                constant_history=average(g+mean_hist),
                additive=average(g+mean_hist+delta.mean(-1, keepdims=True)
                                 - mean_hist.mean(-1, keepdims=True)))


def main(out, public, target, geom, *dirs):
    files = {}
    with np.load(public) as x, np.load(target) as y, np.load(geom) as z:
        bank, truth, contact, g = x['action'], y['y'], y['contact'], z['raw']
    files['geometry'] = digest(geom)

    def read(i, name):
        folder = dirs[i]
        seal = json.loads((folder/'done.json').read_bytes())
        check(seal['public'] == digest(public) and seal['target'] == digest(target), 'joins')
        seeds = []
        for k in seal['seeds']:
            path = folder/f'{name}_{k}.npz'
            files[path.name] = digest(path)
            check(files[path.name] == seal['files'][path.name], 'prediction pin')
            with np.load(path) as p:
                seeds.append(p['risk'].astype(float))
        return np.stack(seeds)

    results = {}
    for name, key, source, dest in [('depth', 'sweep_depth', 0, 2), ('future', 'sweep', 1, 3),
                                    ('signed', 'sweep_noaux', 1, 3)]:
        tests = controls(g, read(source, name), read(dest, key))
        results[name] = {}
        for label, scores in tests.items():
            r = measure(scores, bank, truth, contact)
            # Equal histories give ties. Mean logit corrections have zero interaction
            # per seed, even if averaging probabilities reintroduces a small residual.
            r['parent_brier'] = ((np.exp(-np.logaddexp(0., -scores))-truth)**2
                                 ).reshape(-1, 3*34).mean(1).tolist()
            results[name][label] = r
    with (out/'done.json').open('x') as f:
        json.dump(dict(files=files, results=results), f, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
