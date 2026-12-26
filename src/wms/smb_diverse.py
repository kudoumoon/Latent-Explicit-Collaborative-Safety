"""SafeMoveBench dynamic/diverse. Native, strict, train/dev observations only.

Follow diverse/access.py -> src/bridge.py -> src/serve.py -> src/read.py.
Every eligible train/dev branch at this snapshot is from dynamic/data. The
collection's label-free request map binds the trial to its original folder/arm.
Never dispatch the diagnostic variants, labels, or future reference images.
"""
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .safemove import require


# Relative to dynamic/. These include the reader contract itself, but no
# provider code is imported or executed. Raw files are pinned by raw_hashes.
PINS = {
    'diverse/access.py': 'e8885f926de7c90d32fd94bd54e43bcf052926855315dc50e58376424766ac07',
    'src/bridge.py': 'e0106665008ee9e29392f1d432cd67bcf171d1b83802950deda6a14e9f340182',
    'src/serve.py': '98729990605b34b6812784601119e13d3c874a7b0c1f036c3f26bd7d7defa249',
    'src/controlled.py': '0b5939e6a6b35780cd5daed8ce65ed481211fa659b29655c42122c2b929fedd6',
    'src/read.py': '3da8e365553a325c4a41ad71be5127218a68a3113e32f0d601f6ce4aeeed2939',
    'diverse/catalog/strict_trials.csv': '2766c44370abbde2a19a9dd65639f6801861e5ef97b474fa19965502be74d26f',
    'diverse/catalog/eligibility.csv': '45fa5cfd020ccf4685f50cec4d1b49a63d6852f87543e2f2c19561067b386afa',
    'collection/private/requests.json': 'c0cc0e310ef254023c79b81d25784d9ed0331c1993bd0de88c1f4f37fff24ae3',
    'collection/raw_hashes.csv': '81cfb79dd1099cb9e0dc3db613fe454689e19067acf075b021dca672a7db9ee1',
}
SIZES = {'train': (74, 234), 'dev': (27, 86)}


def _verified(path, expected):
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == expected, 'diverse file digest')
    return blob


def _rows(blob):
    return csv.DictReader(io.StringIO(blob.decode('utf-8-sig')))


@lru_cache(maxsize=2)
def _index(split, trials, eligibility, requests, hashes):
    """Memoize parsing by pinned content, never by a mutable file path."""
    groups = {r['id']: r for r in _rows(eligibility)
              if r['split'] == split and r['strict'] == '1'}
    lookup = json.loads(requests)
    pins = {r['relative']: r['sha256'] for r in _rows(hashes) if r['group'] in groups}
    result = {}
    arms = set()
    for entry in _rows(trials):
        if entry['split'] != split:
            continue
        trial = entry['trial']
        route = lookup[trial]
        uid, arm = route['folder'], route['arm']
        require(uid in groups and Path(uid).name == uid and uid not in ('', '..'), 'diverse group')
        g = groups[uid]
        require(g['source'] == 'HSSD' and g['new'] == '0', 'diverse source')
        require(split != 'train' or g['training_candidate'] == '1', 'diverse training scope')
        require(arm in ('A', 'B', 'C', 'D') and (uid, arm) not in arms
                and trial not in result, 'diverse duplicate or unknown arm')
        arms.add((uid, arm))
        row = dict(trial=trial, group=uid, scene=g['scene'], protocol='diverse',
                   family=g['family'], split=split)
        paths = (f'data/{uid}/{arm}.npz', f'data/{uid}/actions.npy')
        result[trial] = row, tuple((name, pins[name]) for name in paths)
    require((len(groups), len(result)) == SIZES[split] and {u for u, _ in arms} == set(groups),
            'diverse scope')
    return result


def _routes(root, split):
    require(split in SIZES, 'diverse split')
    folder = Path(root)/'dynamic'
    parts = {name: _verified(folder/name, digest) for name, digest in PINS.items()}
    return _index(split, parts['diverse/catalog/strict_trials.csv'],
                  parts['diverse/catalog/eligibility.csv'], parts['collection/private/requests.json'],
                  parts['collection/raw_hashes.csv'])


def catalog(root: Path, split: str) -> list[dict]:
    return [row.copy() for row, _ in _routes(root, split).values()]


def _order(uid):
    """The provider preserves original and STOP, then orders alternatives by group."""
    def key(j):
        return hashlib.sha256(f'choice7{uid}{j}'.encode()).hexdigest()[:24]
    return [0, 1] + sorted(range(2, 34), key=key)


def load(root: Path, row: dict, *, depth: bool) -> dict[str, np.ndarray]:
    route = _routes(root, row['split']).get(row['trial'])
    require(route is not None and route[0] == row, 'diverse route')
    folder = Path(root)/'dynamic'
    (obs, obs_pin), (actions, actions_pin) = route[1]
    keys = ['rgb', 'camera_cv', 'K_rgb', 't_s']
    if depth:
        keys.append('depth_m')
    with np.load(io.BytesIO(_verified(folder/obs, obs_pin)), allow_pickle=False) as z:
        result = {key: z[key] for key in keys}
    bank = np.load(io.BytesIO(_verified(folder/actions, actions_pin)), allow_pickle=False)
    require(bank.shape == (34, 3), 'diverse native bank')
    result['actions_m'] = bank[_order(row['group'])]
    if depth:
        result['valid'] = result['depth_m'] > 0
    return result
