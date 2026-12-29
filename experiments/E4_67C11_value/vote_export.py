"""B0. Read only C9 numeric geometry. No trials, scores, or peer branches."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from .intake import digest, dump
from .motion_votes import attributes, sweep, COUNT, SUPPORT, STATIC
from .ray_extract import KEYS, PINS, CAL, _canonical, _npz


def encode(a, m):
    hit = sweep(m, a)
    measured = sweep(dict(valid=m['valid'], x0=m['measured']), a)
    both = hit & measured & (m['state'] == SUPPORT)[None]
    return dict(hit=np.packbits(hit, axis=0), supported=np.packbits(both, axis=0),
                state=m['state'], valid=m['valid'], xyz=m['x0'][:, STATIC], actions=a)


def decode(data, indices):
    return {k: np.unpackbits(data[k][:, indices], axis=0, count=34).astype(bool)
            for k in ('hit', 'supported')}


def one(args):
    key, prep, pin, out = args
    x = _npz(prep/'geo'/(key+'.npz'), pin, (*CAL, 'depth_m', 'actions_m'))
    a = x.pop('actions_m')
    _canonical(a)
    m = attributes(**x)
    require(np.array_equal(m['indices'], np.arange(COUNT)), 'pixel order')
    code = encode(a, m)
    reverse = decode(encode(a[::-1], m), slice(None))
    for k, mask in decode(code, slice(None)).items():
        require(np.array_equal(reverse[k][::-1], mask), 'vote reversal '+k)
    idx = np.arange(0, COUNT, 130)[::-1]
    sub = encode(a[::-1], attributes(**x, indices=idx))
    for k in ('state', 'valid', 'xyz'):
        require(np.array_equal(code[k][idx], sub[k]), 'old address isolation '+k)
    check = decode(sub, slice(None))
    for k, data in decode(code, idx).items():
        require(np.array_equal(data, check[k][::-1]), 'sampled reversal '+k)
    path = out/(key+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f, **code)
    seal = digest(path)
    restored = _npz(path, seal, code)
    require(all(np.array_equal(restored[k], code[k]) for k in code), 'round trip')
    return key, seal


def main(out, prep):
    require(digest(prep/'done.json') == PINS['prep1'] and (prep/'exit').read_text().strip() == '0',
            'geometry input')
    roster = json.loads((prep/'done.json').read_bytes())
    require(digest(prep/'geo/index.json') == roster['geo'], 'geometry ledger')
    geo = json.loads((prep/'geo/index.json').read_bytes())
    require(set(geo) == set(KEYS), '321 histories')
    jobs = [(k, prep, geo[k], out) for k in KEYS]
    pins = {}
    with ProcessPoolExecutor(4) as pool:
        for key, pin in pool.map(one, jobs):
            pins[key] = pin
            print('verified', key, flush=True)
    require(set(pins) == set(geo), 'vote ledger')
    dump(out/'done.json', dict(records=pins, source=PINS['prep1'], workers=4,
                               bytes=sum(p.stat().st_size for p in out.glob('*.npz'))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
