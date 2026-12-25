"""Seal local score changes without development labels or cross-view maps."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C7A_registration.predict import (
    C4, USE, check, inputs, predict, projection, raw, read, replay, sha, standard)
from experiments.E4_67C5_value.signals import INPUT, tensor, pool

PRIOR = '5ddd176788b3f2d70da7cfb522c3deac090e85e0123a9578a16f267e5d172121'
GPU = '17144c7ddf9fd052c7287d23e6b1735e77c5164aac3a1501497675a75e49307d'
GEO = 'abffa07eafb3936a3f78e0f7953d5c1fe68eb5a1ce5cebfb5ec8d7c67ffd10aa'


def index(path, pin):
    f = path/'index.json'
    check(sha(f) == pin and (path/'exit').read_text().strip() == '0', 'archive')
    return json.loads(f.read_bytes())


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-11, rtol=1e-11)


def split(h):
    check(h.shape[1:] == (15, 26, 8) and np.isfinite(h).all(), 'grid')
    axis = h.mean(2, keepdims=True)+h.mean(1, keepdims=True)-h.mean((1, 2), keepdims=True)
    r = h-axis
    for dim in (1, 2):
        close(r.sum(dim), 0.)
    return axis, r


def pool_terms(s, d):
    """d is zero off mask, s may include -inf. All rows must be live."""
    norm = np.logaddexp.reduce(s, axis=-1, keepdims=True)
    p = np.exp(s-norm)
    u = s+d
    post = u-np.logaddexp.reduce(u, axis=-1, keepdims=True)
    mu = (p*d).sum(-1)
    diff = np.subtract(s-norm, post, out=np.zeros_like(u), where=np.isfinite(s))
    kl = (p*diff).sum(-1)
    check(np.isfinite(mu+kl).all() and kl.min() >= -1e-11, 'pool')
    return mu, kl


def sweep(x, z, w, frozen, old):
    h = projection(z['H'], w)
    axis, r = split(h)
    head = dict(w, H=np.eye(8))

    def apply(v):
        return predict(head, dict(H=v.reshape(-1, 8), G=z['G']), x['d'], x['cmd'])

    def verify(method, l, s):
        ref = old['joint/'+method]
        close(l, np.array(ref['logit'], float))
        check(np.array_equal(s[USE].argmax(1), np.array(ref['top'])[USE]), 'C7-A top')

    l0, s0 = apply(axis)
    verify('axis', l0, s0)
    mask = np.isfinite(s0)
    check(np.array_equal(mask, frozen['mask']), 'C4 mask')
    rows = []
    for k in range(26):
        l, s = apply(h if k == 0 else axis+np.roll(r, k, axis=2))
        if not k:
            replay(frozen, 'joint', l, s)
            verify('full', l, s)
        check(np.array_equal(np.isfinite(s), mask), 'support')
        d = np.subtract(s, s0, out=np.zeros_like(s), where=mask)
        mu, kl = pool_terms(s0[USE], d[USE])
        close(l[USE]-l0[USE], mu+kl)
        rows.append((l, s.argmax(1), d[mask], mu, kl))
    l, top, d, mu, kl = map(np.stack, zip(*rows))
    close(d.sum(0), 0.)
    return dict(axis=l0, base=s0, bins=x['d'], logit=l, top=top, deltas=d, mu=mu, kl=kl)


def panel(geo, gpu, model, head):
    ix = index(geo, GEO)
    meta = index(gpu, GPU)
    check(sha(geo/'features.json') == ix['features'] and meta['source'] == INPUT, 'panel')
    rows = json.loads((geo/'features.json').read_bytes())
    check(len(rows) == len(meta['records']) == 168, 'C5 scope')
    records = []
    for i, (rec, row) in enumerate(zip(meta['records'], rows, strict=True)):
        if i % 7 == 0:
            addr = row['loc']
            check(len(set(addr)) == 2 and min(addr) >= 0 and max(addr) < 390, 'locations')
        check(row['loc'] == addr and rec['prefix'] == meta['records'][i-i % 7]['prefix'], 'C5')
        x = tensor(gpu/f'{i:03d}.pt', rec['file'], (4, 30, 52, 2048))
        h = projection((pool(x[1:3])-model['H_mu'])/model['H_scale'], head)
        values = np.stack([v.reshape(2, 390, 8)[:, addr] for v in (h, *split(h))])
        records.append((values, np.asarray(row['RGB']).reshape(2)))
    blocks, rgb = map(np.stack, zip(*records))
    check(np.isfinite(blocks).all() and np.isfinite(rgb).all(), 'finite')
    return dict(blocks=blocks, rgb=rgb)


def save(path, data):
    with path.open('xb') as f:
        np.savez(f, **data)
    return sha(path)


def main(out, feat, geom, fit, job, prior, geo, gpu):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU')
    torch.set_num_threads(2)
    fi, gi, _, _, dev = inputs(feat, geom, fit)
    ix, previous = index(job, C4), index(prior, PRIOR)
    check(set(dev) == set(ix['predictions']) == set(previous['files']), 'development')
    model = read(job, 'fitted.npz', ix['model'])
    head = {k.split('__')[1]: v for k, v in model.items() if k.startswith('joint__')}
    files = {}
    for step, i in enumerate(dev, 1):
        x = raw(i, feat, geom, fi, gi)
        frozen = read(job, i+'.npz', ix['predictions'][i])
        old = prior/(i+'.json')
        check(sha(old) == previous['files'][i], 'C7-A')
        data = sweep(x, standard(x, model), head, frozen, json.loads(old.read_bytes()))
        files[i] = save(out/(i+'.npz'), data)
        print('sealed', step, flush=True)
    c5 = save(out/'panel.npz', panel(geo, gpu, model, head))
    with (out/'index.json').open('x') as f:
        json.dump(dict(files=files, c4=C4, prior=PRIOR, gpu=GPU, geo=GEO, c5=c5), f)
    print('sealed C5', c5)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
