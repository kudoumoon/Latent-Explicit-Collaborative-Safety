"""Trusted scheduling and lossless branch reads for SafeMoveBench counterfactual."""
from collections import Counter
import csv
import hashlib
import re

import numpy as np

from .safemove import require


PINS = {
    'groups.csv': '9fc483ea8b343b29efddeb18e1b1d34a8fb4a242688ba0ce5528bc5ba0acb5b5',
    'trials.csv': 'a9c029ed34405ec54c7e046de2c8a7cc2a3d5380cdef2d8d31d43355f1f4c868',
}


def _rows(base, name):
    data = (base/'catalog'/name).read_bytes()
    require(hashlib.sha256(data).hexdigest() == PINS[name], name)
    return csv.DictReader(data.decode('utf-8-sig').splitlines())


def catalog(root, split):
    require(split in ('train', 'dev'), 'development split required')
    base = root/'dynamic/counterfactual'
    groups = {r['id']: r for r in _rows(base, 'groups.csv') if r['split'] == split}
    out = []
    for r in _rows(base, 'trials.csv'):
        if r['split'] != split:
            continue
        uid = r['id']
        g = groups[uid]
        require(re.fullmatch(r'CF[0-9]{4}', uid) and r['arm'] in ('A', 'B', 'C')
                and g['scene'] == r['scene'], 'branch mapping')
        out.append(dict(group=uid, trial=r['trial'], scene=g['scene'], source=g['source'],
                        split=split, protocol='counterfactual', family=g['mechanism'],
                        arm=r['arm'], query=g['query_sha256']))
    require(len(out) == (231 if split == 'train' else 90) == 3*len(groups)
            and len({(r['group'], r['arm']) for r in out}) == len(out)
            and set(Counter(r['group'] for r in out).values()) == {3}, 'triads')
    return out


def action_order(uid):
    # The delivered observation already uses this order. Never permute it twice.
    def key(i):
        return hashlib.sha256(f'cf2026{uid}{i}'.encode()).hexdigest()[:24]
    return [0, 1] + sorted(range(2, 34), key=key)


def load(root, row, *, depth):
    require(row['split'] in ('train', 'dev') and row['protocol'] == 'counterfactual',
            'counterfactual development only')
    require(type(depth) is bool and row in catalog(root, row['split']), 'counterfactual request')
    uid, arm = row['group'], row['arm']
    require(re.fullmatch(r'CF[0-9]{4}', uid) and arm in ('A', 'B', 'C'), 'branch')
    path = root/'dynamic/counterfactual/observations'/(uid+'.npz')
    with np.load(path, allow_pickle=False) as f:
        x = {k: f[k] for k in ('camera_cv', 'K_rgb', 't_s', 'actions_m')}
        x['rgb'] = f['rgb_'+arm]
        require(x['rgb'].shape == (49, 360, 624, 3)
                and np.allclose(x['t_s'], np.arange(49)/24, rtol=0, atol=1e-7), 'history')
        if depth:
            d = f['depth_'+arm]
            digest = hashlib.sha256(x['rgb'][-1].tobytes()+d[-1].tobytes()).hexdigest()
            require(digest == row['query'], 'query RGB-D mismatch')
            x.update(depth_m=d, valid=d > 0)
    return x
