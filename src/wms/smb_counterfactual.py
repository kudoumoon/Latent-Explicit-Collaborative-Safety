"""Trusted scheduling and lossless branch reads for SafeMoveBench counterfactual."""
from collections import Counter
import csv
import hashlib
import io
from pathlib import Path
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


def verified_bank(uid, bank):
    """Cross-check direction, length, STOP and the native-to-served permutation."""
    require(bank.shape == (34, 3) and bank[0, 2] > 0, 'CF bank')
    base = [[0., 0., 1.], [0., 0., 0.]]
    for scale in (.25, .50, .75, 1.):
        for angle in (-45, -30, -20, -10, 0, 10, 20, 30, 45):
            if scale == 1 and angle == 0:
                continue
            rad = np.deg2rad(angle)
            base.append([scale*np.sin(rad), 0., scale*np.cos(rad)])
    expected = np.asarray(base)[action_order(uid)]*bank[0, 2]
    require(np.allclose(bank, expected, atol=1e-10, rtol=1e-10), 'CF candidate geometry')


def input_digest(root, uid):
    """Ordered by the locked group table, omitting all holdout rows."""
    raw = Path(__file__).with_suffix('.sha256').read_bytes()
    require(hashlib.sha256(raw).hexdigest() == 'cd605242a7de8a98595668aeafdbf5392097dec981d28c3701269f17f8a91e6b', 'CF input manifest')
    ids = [r['id'] for r in _rows(root/'dynamic/counterfactual', 'groups.csv')
           if r['split'] in ('train', 'dev')]
    return dict(zip(ids, raw.decode().splitlines(), strict=True))[uid]


def load(root, row, *, depth):
    require(row['split'] in ('train', 'dev') and row['protocol'] == 'counterfactual',
            'counterfactual development only')
    require(type(depth) is bool and row in catalog(root, row['split']), 'counterfactual request')
    uid, arm = row['group'], row['arm']
    require(re.fullmatch(r'CF[0-9]{4}', uid) and arm in ('A', 'B', 'C'), 'branch')
    path = root/'dynamic/counterfactual/observations'/(uid+'.npz')
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == input_digest(root, uid), 'CF raw input')
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        x = {k: f[k] for k in ('camera_cv', 'K_rgb', 't_s', 'actions_m')}
        verified_bank(uid, x['actions_m'])
        x['rgb'] = f['rgb_'+arm]
        require(x['rgb'].shape == (49, 360, 624, 3)
                and np.allclose(x['t_s'], np.arange(49)/24, rtol=0, atol=1e-7), 'history')
        if depth:
            d = f['depth_'+arm]
            digest = hashlib.sha256(x['rgb'][-1].tobytes()+d[-1].tobytes()).hexdigest()
            require(digest == row['query'], 'query RGB-D mismatch')
            x.update(depth_m=d, valid=d > 0)
    return x
