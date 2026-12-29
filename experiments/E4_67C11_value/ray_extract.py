"""C11-D. Private CPU feature export from the sealed C9 numerical inputs.

From the research root, with a new run directory OUT:
    PYTHONPATH=src python -B -m experiments.E4_67C11_value.ray_extract \
        OUT SMB_ROOT PREP1 PILOT1 FULL1 A0 --workers 4

Only the coordinator resolves the train/dev roster, never the candidate table.
Each worker receives one numeric history and its upstream checksums. Consume a
completed archive only after checking the job exit and the registered done.json
hash. For example, with out a Path and done the verified JSON dictionary:
    x = read_one(out, '000', done['records']['000'])
    a = x['actions'][17]  # C9 canonical column, not the served action ID.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from experiments.E4_67C9_motion.prepare import canon, save, sha
from wms.safemove import require
from wms.smb_counterfactual import catalog, verified_bank
from .intake import fingerprint, load
from .replay import receipt
from .ray import TICKS, addresses, features


# docs/goal/E4_67C9/{A,B}/runs.csv, task c927{prep1,pilot1,full1}.
PINS = {
    'prep1': '22d22eb2f7431ffb2b7668d5cbb225a7991e3e2bbad5da12b17c5589cda4f4ca',
    'pilot1': '904597ceea6fcac455df9991dd4e19ab83c8f9f8aa877d65ab31fb695177f104',
    'full1': '654f748f2a635a0f50c06981a030e89394786f88635c5c4542c2f07d1395b0f7',
}
KEYS = tuple(f'{j:03d}' for j in range(321))
CAL = ('K_rgb', 'camera_cv', 't_s')
BLOCKS = dict.fromkeys(('position', 'depth', 'H', 'shift_H', 'global_H', 'Z', 'rgb'), 432)
BLOCKS.update(last_position=144, last_depth=144)


@dataclass(frozen=True)
class Source:
    key: str
    prep: Path
    capture: Path
    geo: str
    vision: str
    meta: str


def _checked(path, pin):
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == pin, 'C11 digest mismatch '+path.name)
    return blob


def _npz(path, pin, names):
    with np.load(io.BytesIO(_checked(path, pin)), allow_pickle=False) as f:
        require(sorted(f.files) == sorted(names), 'C11 numeric field boundary')
        return dict(f)


def admission(prep, pilot, full):
    """Check the immutable inputs and the one-plus-320 capture split."""
    def receipt(folder, name):
        require((folder/'exit').read_text().strip() == '0', 'C9 upstream exit '+name)
        return json.loads(_checked(folder/'done.json', PINS[name]))

    src, one, rest = (receipt(folder, name) for folder, name in
                      ((prep, 'prep1'), (pilot, 'pilot1'), (full, 'full1')))
    mapping = json.loads(_checked(prep/'private.json', src['mapping']))
    g, v = (json.loads(_checked(prep/name/'index.json', src[name])) for name in ('geo', 'vision'))
    require(src['histories'] == 321 and all(sorted(x) == list(KEYS) for x in (g, v, mapping)),
            'C9 input coverage')
    # The pilot's independent index was serialized with C9 prepare.save.
    pilot_index = (json.dumps({'000': v['000']}, indent=2)+'\n').encode()
    require((one['start'], one['end']) == (0, 1) and set(one['records']) == {'000'}
            and one['input'] == hashlib.sha256(pilot_index).hexdigest(), 'C9 pilot coverage')
    require((rest['start'], rest['end']) == (1, 321)
            and sorted(rest['records']) == list(KEYS[1:]) and rest['input'] == src['vision'],
            'C9 full coverage')
    meta = {**one['records'], **rest['records']}
    jobs = [Source(i, prep, pilot if i == '000' else full, g[i], v[i], meta[i]) for i in KEYS]
    return mapping, jobs


def routes(root, mapping):
    """Reproduce C9 dispatch order with only the two frozen routing catalogues."""
    rng = np.random.default_rng(90453)
    rows = []
    for split, count in (('train', 231), ('dev', 90)):
        batch = catalog(root, split)
        require(len(batch) == count and all(r['split'] == split for r in batch), 'C9 split')
        rng.shuffle(batch)
        rows.extend(batch)
    require(len({r['trial'] for r in rows}) == len(KEYS) and set(mapping) == set(KEYS),
            'C9 history identity')
    result = {}
    for key, row in zip(KEYS, rows, strict=True):
        m = mapping[key]
        require(m['trial'] == row['trial'] and m['split'] == row['split']
                and sorted(m['order']) == list(range(34)), 'C9 dispatch mismatch '+key)
        result[key] = (row['group'], row['query'], m['order'])
    return result


def _state(job, k):
    """Verify C9 BF16 capture without importing model training or scoring code."""
    import torch
    meta = json.loads(_checked(job.capture/(job.key+'.json'), job.meta))
    model_k = k.astype(np.float64)
    model_k[:2, 2] += .5
    model_k[:2] /= np.array([[624.], [360.]])
    require(meta['index'] == job.key and meta['source'] == job.vision
            and meta['slots'] == 13 and meta['frame_ids'] == list(TICKS)
            and np.array_equal(meta['model_k'], model_k)
            and meta['native_repeat'] == (job.key == '000'), 'C9 capture registration')
    blob = _checked(job.capture/(job.key+'.pt'), meta['sha'])
    require(len(blob) == meta['bytes'], 'C9 tensor size')
    with io.BytesIO(blob) as stream:
        data = torch.load(stream, map_location='cpu', weights_only=True)
    require(set(data) == {'H', 'Z'} and data['H'].shape == (13, 30, 52, 2048)
            and data['Z'].shape == (13, 30, 52, 32)
            and all(t.dtype == torch.bfloat16 for t in data.values()), 'C9 native tensors')
    tail = data['H'][-4:].contiguous().view(torch.uint8).numpy().tobytes()
    require(hashlib.sha256(tail).hexdigest() == meta['tail'], 'C9 native tail')
    return data


def _canonical(a):
    require(a.shape == (34, 3) and np.isfinite(a).all() and not a[:, 1].any()
            and np.array_equal(canon(a), np.arange(34))
            and (a == 0).all(1).sum() == 1, 'C9 canonical actions')


def _validate(x):
    _canonical(x['actions'])
    require(set(x) == {*BLOCKS, 'actions'} and
            all(x[k].shape == (34, n) and x[k].dtype == np.float64 and np.isfinite(x[k]).all()
                for k, n in BLOCKS.items()), 'C11 feature layout')


def read_one(out, key, pin):
    """Load one private row with an externally checked receipt, no catalogue."""
    require(key in KEYS, 'C11 history range')
    x = _npz(Path(out)/'features'/(key+'.npz'), pin, {*BLOCKS, 'actions'})
    _validate(x)
    return x


def _worker_init():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.umask(0o077)


def extract_one(job, out):
    """Read only the registered numerical fields. Keep this history isolated."""
    key = job.key
    g = _npz(job.prep/'geo'/(key+'.npz'), job.geo, (*CAL, 'depth_m', 'actions_m'))
    v = _npz(job.prep/'vision'/(key+'.npz'), job.vision, (*CAL, 'rgb'))
    a, d, rgb = g['actions_m'], g['depth_m'], v['rgb']
    _canonical(a)
    require(all(np.array_equal(g[k], v[k]) for k in CAL) and rgb.dtype == np.uint8,
            'C9 modality registration')
    calib = {k: g[k] for k in CAL}
    inputs = dict(depth_m=d, rgb=rgb, **_state(job, g['K_rgb']))
    r = addresses(**calib, actions_m=a)
    x = features(r, **inputs)
    # The extra evaluations exercise the full numerical readout without changing
    # the candidate bank. Column 17 is a fixed non-STOP canonical example.
    for idx in (slice(None, None, -1), slice(17, 18)):
        other = features(addresses(**calib, actions_m=a[idx]), **inputs)
        require(x.keys() == other.keys() and all(
            np.allclose(x[k][idx], other[k], rtol=0, atol=1e-12) for k in x),
            'C11 action dependence '+key)
    x['actions'] = a
    _validate(x)
    path = out/'features'/(key+'.npz')
    with path.open('xb') as f:
        np.savez(f, **x)
    pin = sha(path)
    stored = read_one(out, key, pin)
    require(all(np.array_equal(b, stored[k]) for k, b in x.items()), 'C11 archive round trip')
    check = fingerprint(dict(**calib, **vars(r), actions=a, position=x['position'],
                             last_position=x['last_position'], last_depth=x['last_depth']))
    query = hashlib.sha256(rgb[-1].tobytes()+d[-1].tobytes()).hexdigest()
    return key, pin, a, check, query


def verify_triads(roster, checks):
    """Coordinator only. Require matching addresses and delivered action order."""
    require(set(roster) == set(checks) == set(KEYS), 'C11 complete roster')
    groups = defaultdict(list)
    for key in KEYS:
        uid, query, order = roster[key]
        a, check, actual = checks[key]
        require(query == actual, 'C11 terminal RGB-D '+key)
        verified_bank(uid, a[np.argsort(order)])
        groups[uid].append((check, query, key < '231'))
    require(len(groups) == 107 and all(len(x) == 3 and len(set(x)) == 1 for x in groups.values()),
            'C11 triad address or split mismatch')
    return {key: checks[key][1] for key in KEYS}


def verify_a0(archive, mapping, jobs):
    entries = {e['trial']: e for e in receipt(archive) if e['protocol'] == 'counterfactual'}
    require(len(entries) == 90, 'A0 coverage')
    for job in jobs[231:]:
        reg = mapping[job.key]
        entry = entries.pop(reg['trial'])
        cache = load(archive, entry)
        g = _npz(job.prep/'geo'/(job.key+'.npz'), job.geo, (*CAL, 'depth_m', 'actions_m'))
        v = _npz(job.prep/'vision'/(job.key+'.npz'), job.vision, (*CAL, 'rgb'))
        obs = dict(v, depth_m=g['depth_m'], valid=g['depth_m'] > 0)
        require(fingerprint(obs) == entry['observation']
                and np.array_equal(cache['actions_m'][reg['order']], g['actions_m'])
                and np.array_equal(cache['request_s'], np.linspace(0., 1., 121))
                and all(np.array_equal(cache[k], g[k]) for k in (*CAL, 'depth_m')),
                'A0 vs C9 observations, actions, clock')
    require(not entries, 'A0 unseen')
    return sha(archive/'done.json')


def main(out, root, prep, pilot, full, archive, workers):
    require(1 <= workers <= 8, 'C11 CPU worker count')
    # Spawn starts a new interpreter, so these limits precede worker imports.
    for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.umask(0o077)
    mapping, jobs = admission(prep, pilot, full)
    roster = routes(root, mapping)
    source = verify_a0(archive, mapping, jobs)
    require(not (out/'done.json').exists(), 'C11 output already sealed')
    (out/'features').mkdir(mode=0o700)
    records, checks = {}, {}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn'),
                             initializer=_worker_init) as pool:
        results = pool.map(extract_one, jobs, [out]*len(jobs))
        for expected, (key, pin, a, check, query) in zip(KEYS, results, strict=True):
            require(key == expected, 'C11 extraction order')
            records[key], checks[key] = pin, (a, check, query)
            print('verified', key, flush=True)
    proof = verify_triads(roster, checks)
    save(out/'addresses.json', proof)
    save(out/'done.json', dict(stage='C11D', a0=source, inputs=PINS, records=records, workers=workers,
                               train=231, dev=90, triads=107, blocks=BLOCKS,
                               addresses=sha(out/'addresses.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'root', 'prep', 'pilot', 'full', 'archive'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--workers', type=int, default=1)
    main(**vars(parser.parse_args()))
