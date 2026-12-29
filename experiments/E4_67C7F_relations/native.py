"""C7-F2. Fixed train landmark coordinates of native token content at two HY blocks."""
from pathlib import Path
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C3_views.model import inputs
from experiments.E4_67C2_local.run import sha, check, read
from experiments.E4_67CR_inventory.extract import PINS

ANCHORS = '8b45726217896a2e916d07ead68256b84b8de84ef7bcb2e41f86065137d72444'


def token_ids(p):
    slot, pos = np.divmod(np.asarray(p), 390)
    start = (slot+1)*1560+(pos//26)*104+(pos % 26)*2
    return torch.from_numpy(start[:, None]+np.array([0, 1, 52, 53]))


def signals(record, pos):
    ids = token_ids(pos)
    for layer in (15, 33):
        branch = record['blocks'][layer]
        def four(v):
            check(v.dtype == torch.bfloat16 and v.shape[1:] == (2048,), 'native')
            return v[ids].double()

        h = four(branch['hidden'])
        c = four(branch['attention'][0])
        post = four(branch['post_attention'])
        inp = four(branch['input'])
        # Native 2 by 2 contrasts, before any temporal pooling.
        for key, x in [('H', h.mean(1)), ('C', c.mean(1)),
                       ('A', (post-inp).mean(1)), ('M', (h-post).mean(1)),
                       ('E', h.std(1, unbiased=False))]:
            check(torch.isfinite(x).all().item(), 'finite')
            yield key+str(layer), x.numpy()


def open_native(root, key, digest, info):
    path, meta = root/(key+'.pt'), root/(key+'.json')
    check(sha(meta) == digest, 'receipt')
    d = json.loads(meta.read_bytes())
    check(d['sha'] == info['pin'] and d['source'] == info['source'] and
          d['slots'] == info['slots']+5 and d['index'] == int(key) and
          path.stat().st_size == d['bytes'], 'identity')
    return path


def main(out, pilot, rest, feat, geom, fit):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU')
    torch.set_num_threads(2)
    fi, gi, pi, train, dev = inputs(feat, geom, fit)
    check(sha(fit/'anchors.npy') == ANCHORS, 'C2 landmarks')
    ids = np.load(fit/'anchors.npy', allow_pickle=False)[:128]
    check(len(np.unique(ids)) == 128 and ids.min() >= 0, 'ids')
    sources = {}
    for root, pin in zip([pilot, rest], PINS, strict=True):
        check(sha(root/'done.json') == pin, 'raw')
        for key, digest in json.loads((root/'done.json').read_bytes())['records'].items():
            i = f'{int(key):03d}'
            if i in fi:
                check(i not in sources, 'duplicate')
                sources[i] = open_native(root, i, digest, fi[i])
    check(set(sources) == set(fi), 'panel')
    markers, start = {}, 0
    for i in train:
        size = fi[i]['slots']*390
        row = np.flatnonzero((ids >= start) & (ids < start+size))
        if len(row):
            data = torch.load(sources[i], mmap=True, weights_only=True, map_location='cpu')
            for k, x in signals(data, ids[row]-start):
                markers.setdefault(k, np.full((128, x.shape[1]), np.nan))[row] = x
            del data
        start += size
    check(start == pi['train_cells'] and ids.max() < start, 'train')
    basis = {}
    for k, m in markers.items():
        mu = m.mean(0)
        center = m-mu
        scale = (center**2).sum(1).mean()
        check(np.isfinite(scale) and scale > 0, 'landmark scale')
        basis[k] = mu, center.T/scale
    files = {}
    for i in train+dev:
        path = sources[i]
        stamp = path.stat().st_ctime_ns
        check(sha(path) == fi[i]['pin'], 'activation hash')
        data = torch.load(path, mmap=True, weights_only=True, map_location='cpu')
        ref = read(feat, i+'.npz', fi[i]['sha'])
        cells = {}
        for k, x in signals(data, np.arange(fi[i]['slots']*390)):
            if k in ('H33', 'C33'):
                np.testing.assert_array_equal(x, ref[k[0]])
            mu, W = basis[k]
            cells[k] = (x-mu) @ W
            check(np.isfinite(cells[k]).all(), 'compressed')
        del data, ref
        check(stamp == path.stat().st_ctime_ns, 'concurrent write')
        dest = out/(i+'.npz')
        with dest.open('xb') as f:
            np.savez(f, **cells)
        files[i] = sha(dest)
        print('verified', i, len(files), flush=True)
    with (out/'basis.npz').open('xb') as f:
        np.savez(f, ids=ids, **{k+t: v for k, u in basis.items() for t, v in zip(('m','w'), u)})
    with (out/'index.json').open('x') as f:
        json.dump(dict(files=files, anchors=ANCHORS, basis=sha(out/'basis.npz'),
                       feat=sha(feat/'index.json'), pins=PINS), f)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
