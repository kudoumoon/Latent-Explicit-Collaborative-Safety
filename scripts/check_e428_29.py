"""Standalone rescore of public held-out results. No models, checkpoints or CUDA."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


def require(ok):
    if not ok:
        raise ValueError('public evidence mismatch')


def rows(n, name):
    root = Path(f'docs/goal/E4_{n}/data')
    body = (root/name).read_bytes()
    require(sha256(body).hexdigest() == json.loads((root/'record.json').read_bytes())['files'][name])
    if name.endswith('.jsonl'):
        return [json.loads(s) for s in body.splitlines()]
    return json.loads(body)


def interval(x, seed):
    draws = np.random.default_rng(seed).integers(12, size=(10000, 12))
    return [x.mean(), *np.percentile(x[draws].mean(1), [2.5, 97.5])]


def readout():
    t = rows(28, 'truth.jsonl')
    raw = rows(28, 'predictions.jsonl')
    s = rows(28, 'summary.json')
    require([tuple(r['name']) for r in t] == list(product(range(41501, 41513), 'OLRB')))
    y = np.array([r['y'] for r in t]).reshape(12, -1)
    status = np.array([r['decisions'] for r in t]).reshape(y.shape)
    require(y.shape == (12, 824) and np.bincount(y.ravel()).tolist() == s['truth'])
    print('status', [(k, np.bincount(y[status == k], minlength=3).tolist()) for k in np.unique(status)])
    scores = {}
    for key, model in s['models'].items():
        pred = [r for r in raw if r['arm'] == key]
        require([r['seed'] for r in pred] == s['seeds'])
        x = np.array([r['state'] for r in pred]).reshape(y.shape)
        matrix = np.bincount((3*y+x).ravel(), minlength=9).reshape(3, 3)
        require(matrix.tolist() == model['confusion'])
        scores[key] = dict(accuracy=(x == y).mean(1))
        for label, idx in [('contact', 1), ('penetration', 2), ('free', 0)]:
            n = (y == idx).sum(1)
            require(np.all(n > 0))
            scores[key][label] = ((y == idx) & (x == idx)).sum(1)/n
        print(key, 'contact recall', interval(scores[key]['contact'], 428))
    for a, b in [('early', 'late'), ('witness', 'geometry'), ('combined', 'geometry'),
                 ('combined', 'witness'), ('witness', 'address')]:
        print(a, 'minus', b, {k: interval(scores[a][k]-scores[b][k], 428) for k in scores[a]})
    print('early worst', 41501+int(scores['early']['accuracy'].argmin()),
          float(scores['early']['accuracy'].min()))


def increment():
    keys = list(product(range(41501, 41513), 'OLRB', ('left', 'right'), [0, 1]))
    a = rows(29, 'labels.jsonl')
    z = rows(29, 'predictions.jsonl')
    s = rows(29, 'summary.json')['models']

    def values(r, name):
        require([(i['seed'], i['world'], i['side'], i['n']) for i in r] == keys)
        return np.array([i[name] for i in r]).reshape(12, 8, 2)

    actual = values(a, 'loss')
    gains = {}
    for arm, report in s['arms'].items():
        pred = values([r for r in z if r['model'] == arm], 'estimate')
        selected = pred == pred.min(2, keepdims=True)
        gain = actual.mean(2)-(selected*actual).sum(2)/selected.sum(2)
        gains[arm] = gain.mean(1)
        require(np.allclose(gains[arm], report['gains'], atol=1e-14, rtol=0))
        if arm == 'b27':
            print('b27 worst and best', [(41501+i//8, i % 8, gain.ravel()[i])
                  for i in (int(gain.argmin()), int(gain.argmax()))])
    for name, r in s['versus'].items():
        diff = interval(gains['b27']-gains[name], 429)
        require(np.allclose(diff, [r['gain_difference'], *r['ci95']], atol=1e-14, rtol=0))
        print('B27 minus', name, diff)


if __name__ == '__main__':
    readout()
    increment()
