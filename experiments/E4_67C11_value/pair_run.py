"""B5. Seal two-frame evidence without consulting references or mid-frame depth."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from .foreground_score import read_blind, B3
from .intake import dump, digest
from .loc_metrics import _select
from .panels import check
from .ray_extract import PINS, CAL, _npz, routes, _canonical
from .value_predict import frozen, registered, shifts
from .paired_check import verify

B4 = 'b68b2ef8dc097be4fccab4b5472ce1ba9e203d107241054c3720d76e7ad9ae57'


def proposals(root, prep, writer, screen, legacy):
    blind = read_blind(writer, B4, screen)
    plans = {k: _select(x)[1].reshape(90, 12, 12)[:, 4:, 0] for k, x in blind.items()}
    meta = check(writer, B4)
    prev = registered(legacy, 'K', 'cx27write3')
    stored = frozen(legacy, meta['parts'])
    parent = check(prep, PINS['prep1'])
    require(digest(prep/'private.json') == parent['mapping'], 'C9 roster')
    perm = shifts(routes(root, json.loads((prep/'private.json').read_bytes())))
    for seed in (1051, 2027):
        key = 'H_'+str(seed)
        plans['K_'+key] = stored[key+'_one'].reshape(90, 12, 12)[:, 4:, 0]
        for j, peer in enumerate(perm):
            plans['peer'+str(j+1)+'_'+key] = plans[key][peer]
    require(len(plans) == 22 and all(x.shape == (90, 8) for x in plans.values()), 'B5 plans')
    return plans, prev


def ledger(prep):
    parent = check(prep, PINS['prep1'])
    require(digest(prep/'geo/index.json') == parent['geo'], 'C9 ledger')
    return json.loads((prep/'geo/index.json').read_bytes())


def observation(prep, pins, key):
    obs = _npz(prep/'geo'/(key+'.npz'), pins[key], (*CAL, 'depth_m', 'actions_m'))
    _canonical(obs['actions_m'])
    return obs


def main(out, root, prep, writer, screen, legacy):
    plans, k_pin = proposals(root, prep, writer, screen, legacy)
    pins = ledger(prep)
    order = sorted(plans)
    addresses = np.stack([plans[k] for k in order])
    with (out/'addresses.npz').open('xb') as f:
        np.savez(f, **plans)
    results = {}
    for i in range(90):
        key = f'{231+i:03d}'
        obs = observation(prep, pins, key)
        records = []
        for idx in addresses[:, i]:
            result = verify(idx, **obs)
            backward = verify(idx, **dict(obs, actions_m=obs['actions_m'][::-1]))
            for k, v in result.items():
                reverse = backward[k][::-1] if k in ('first', 'both') else backward[k]
                require(np.array_equal(v, reverse), 'action permutation')
            records.append(result)
        data = {k: np.stack([x[k] for x in records]) for k in records[0]}
        path = out/(key+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f, **data, actions=obs['actions_m'])
        results[key] = digest(path)
        if (i+1) % 10 == 0:
            print('endpoint', i+1, flush=True)
    dump(out/'done.json', dict(records=results, prep=PINS['prep1'], foreground=B4, screen=B3,
                               legacy=k_pin, order=order, proposals=digest(out/'addresses.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
