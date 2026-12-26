"""Frozen physical proposal controls. Independent of HY and all target data."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from .prepare import save, sha
from .geometry import features
from wms.safemove import require


def verify_input(folder):
    require((folder/'exit').read_text().strip() == '0', 'input exit')
    info = json.loads((folder/'done.json').read_bytes())
    for key, path in (('mapping', 'private.json'), ('vision', 'vision/index.json'),
                      ('geo', 'geo/index.json')):
        require(sha(folder/path) == info[key], 'intake hash '+key)
    require(info['histories'] == 321, 'scope')
    return info


def extract(folder, out, start, end):
    source = verify_input(folder)
    roster = json.loads((folder/'geo/index.json').read_bytes())
    result = {}
    clock = time.monotonic()
    for j in range(start, end):
        i = f'{j:03d}'
        p = folder/'geo'/(i+'.npz')
        require(sha(p) == roster[i], 'geometry source')
        with np.load(p, allow_pickle=False) as raw:
            require(set(raw.files) == {'actions_m', 'depth_m', 'camera_cv', 'K_rgb', 't_s'},
                    'field boundary')
            x = dict(raw)
        data = features(**x)
        if j == start:
            swap = features(**dict(x, actions_m=x['actions_m'][::-1]))
            for name, field in data.items():
                match = swap[name] if name in ('global', 'sites') else swap[name][::-1]
                require(np.array_equal(field, match, equal_nan=True), 'permutation '+name)
        require(all(np.isfinite(a).all() for k, a in data.items()
                    if k not in ('velocity', 'accel')), 'finite')
        dest = out/(i+'.npz')
        with dest.open('xb') as f:
            np.savez(f, **data, actions=x['actions_m'])
        result[i] = sha(dest)
        print('computed', i, round(time.monotonic()-clock, 2), flush=True)
    save(out/'done.json', dict(records=result, source=source['geo']))


if __name__ == '__main__':
    f, o, start, end = sys.argv[1:]
    extract(Path(f), Path(o), int(start), int(end))
