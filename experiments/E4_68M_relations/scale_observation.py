"""M73a. Acquire a fold-independent trajectory representation on 162 train histories."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import event_field as field, event_read as read
from .leverage import check, digest, pinned, seal

OBS = '244527c0f6447f37941f023b527c8eb945723aa241e8ee76ec317b7ae9a95487'
VIEWS = ('local', 'pseudo', 'shifted', 'broadcast')


def geometry(public, ids, mass, old):
    rows = []
    for i, h in enumerate(ids):
        _, g = read.weights(public['z'][h], public['k'][h], public['action'][h])
        check(np.allclose(g, old[i], atol=1.e-10, rtol=0.), 'history geometry')
        rows.append(g)
    # Each interval carries current geometry, followed by observed historical geometry.
    x = np.array(rows).reshape(len(rows), 34, 3, 2, 8)
    return dict(geometry=np.concatenate([x.reshape(len(ids), 34, -1), mass], -1),
                current=np.concatenate([x[..., 0, :].reshape(len(ids), 34, -1), mass], -1))


def save(out, key, value):
    check(np.isfinite(value).all(), 'non-finite '+key)
    with (out/key).open('xb') as f:
        np.save(f, value, allow_pickle=False)
    return digest(out/key)


def main(out, data, obs, fit, taps, cap, *batches):
    torch.set_num_threads(3)
    check(pinned(out, obs) == OBS and pinned(out, fit) == field.ir.PINS['fit'] and
          pinned(out, taps) == field.bs.CACHE, 'dependencies')
    previous = json.loads((obs/'done.json').read_bytes())
    pins = [digest(cap/'done.json'), *(pinned(out, d) for d in batches)]
    check(pins == previous['captures'] == json.loads((fit/'done.json').read_bytes())['batches'][1:],
          'different captures')
    ids, public = field.ir.public_inputs(data)
    action = public['action'][ids]
    valid = public['z'][ids, 48].reshape(len(ids), -1) > 0.
    check(np.array_equal(ids[:39], np.arange(39)) and len(ids) == 162 and
          valid.shape == (162, 1560), 'selection')
    old = {}
    for key in ('ids', 'action', 'geom'):
        path = obs/(key+'.npy')
        check(digest(path) == previous['files'][path.name], 'reference '+key)
        old[key] = np.load(path, allow_pickle=False)
    check(np.array_equal(ids, old['ids']) and np.array_equal(action, old['action']), 'input order')
    # Check all public geometry before the slower native replay.
    geo = geometry(public, ids, np.zeros((len(ids), 34, 3)), old['geom'])
    fake = field.motions(action, True)[..., 1:]
    native, fields, pools, mass = field.build(public, ids, np.arange(len(ids)), valid,
                                              action, fake, taps, cap, batches)
    for g in geo.values():
        g[..., -3:] = mass
    check(all(v.shape == (162, 34, 3*6144) and v.dtype == np.float64 for v in pools), 'raw width')
    check(len(native) == len(fields) == 39, 'F3 coverage')
    for j in range(39):
        q, p = fields[j]
        check(np.array_equal(q, fields[3*(j//3)][0]) and
              np.array_equal(p, fields[3*(j//3)][1]), 'endpoint')
        for k, (a, x) in enumerate([(q, native[j][0]), (p, native[j][0]), (q, native[j][1])]):
            check(np.allclose((a@x).reshape(34, -1), pools[k][j], atol=1.e-10, rtol=0.),
                  'native pooling')
    arrays = dict(ids=ids, action=action, valid=valid, fake=fake, **geo, **dict(zip(VIEWS, pools)))
    files = {k+'.npy': save(out, k+'.npy', v) for k, v in arrays.items()}
    seal(out, files=files, observations=OBS, taps=field.bs.CACHE, pins=pins,
         data=digest(data/'done.json'), fit=field.ir.PINS['fit'], script=digest(Path(__file__)),
         field=digest(Path(field.__file__)), rows=len(ids), width=pools[0].shape[-1],
         shape={k:list(v.shape) for k, v in arrays.items()}, bytes=sum(v.nbytes for v in arrays.values()),
         scope='Train-side observation cache. No outcome arrays, no learned geometry or prior.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
