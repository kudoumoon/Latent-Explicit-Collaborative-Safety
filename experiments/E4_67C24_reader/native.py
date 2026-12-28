"""C24. Read the frozen V11 C7-F old slots and C2 candidate projections.

load(root, split) never opens an evaluation file. root contains outputs/.
Call targets separately, for development only after sealing predictions.
"""
import json
from pathlib import Path

import numpy as np

from experiments.E4_67C2_local.geometry import bank_check, check, ray, sweep
from experiments.E4_67C2_local.run import sha
from experiments.E4_67C3_views.model import FEATURES, GEOM


FEATURE = 'E4_67C2_local/run_20261224_171238_751072'
GEOMETRY = 'E4_67C2_local/run_20261224_171545_912237'
NATIVE = ('E4_66C_hy/run_20261224_081746_834480', 'E4_66C_hy/run_20261224_082507_277186')
CONTROL = 'E4_67C4_safety/run_20261224_191509_902536'
C4 = '5da9a781466bbe9a3d94778639a36def2ccdaae4c5cbb2a72f1e0d9ad441f091'
LAYERS = (15, 33)
TILES = 15 * 26
MAX_CELLS = 7 * TILES
USE = np.arange(34) != 1


def _receipt(folder, pin, name='index.json'):
    path = folder/name
    check((folder/'exit').read_text().strip() == '0' and sha(path) == pin,
          f'C24 input receipt {folder.name}')
    return json.loads(path.read_bytes())


def _fields(path, pin, names):
    check(sha(path) == pin, f'C24 input digest {path.name}')
    with np.load(path, allow_pickle=False) as f:
        return tuple(f[k] for k in names)


def _panel(base, split):
    check(split in ('train', 'dev'), 'V11 train/dev only')
    fi = _receipt(base/FEATURE, FEATURES)
    gi = _receipt(base/GEOMETRY, GEOM)
    check(set(fi) == set(gi) and len(fi) == 51 and
          all(fi[i]['source'] == gi[i]['source'] and fi[i]['slots'] in (3, 7) for i in fi),
          'C2 feature and geometry identity')
    keys = {s: sorted(i for i in gi if gi[i]['split'] == s) for s in ('train', 'dev')}
    a, b = ({gi[i]['group'] for i in keys[s]} for s in ('train', 'dev'))
    check((len(keys['train']), len(keys['dev']), len(a), len(b)) == (28, 23, 14, 11)
          and a.isdisjoint(b), 'V11 split or group leakage')
    return fi, gi, keys[split]


def _sources(base, fi, keys):
    from experiments.E4_67C7F_relations.native import PINS, open_native

    paths = {}
    for name, pin in zip(NATIVE, PINS, strict=True):
        folder = base/name
        for raw, digest in _receipt(folder, pin, 'done.json')['records'].items():
            key = f'{int(raw):03d}'
            if key in keys:
                check(key not in paths, 'duplicate V11 capture')
                paths[key] = open_native(folder, key, digest, fi[key])
    check(set(paths) == set(keys), 'missing V11 capture')
    return paths


def _hidden(path, feature, desc, dest):
    """Use identical token indices and reduction order to C7-F, before its compression."""
    import torch
    from experiments.E4_67C7F_relations.native import token_ids

    stamp = path.stat().st_ctime_ns
    check(sha(path) == desc['pin'], 'native tensor digest')
    record = torch.load(path, mmap=True, map_location='cpu', weights_only=True)
    slots = desc['slots']
    ids = token_ids(np.arange(slots*TILES))
    for j, layer in enumerate(LAYERS):
        h = record['blocks'][layer]['hidden']
        check(h.dtype == torch.bfloat16 and h.shape == ((slots+5)*1560, 2048),
              'native hidden layout')
        # The first slot and last four are excluded from the address space.
        dest[:, j] = h[ids].double().mean(1).numpy()
    check(path.stat().st_ctime_ns == stamp and np.isfinite(dest).all(), 'capture drift')
    ref, = _fields(feature, desc['sha'], ('H',))
    check(np.array_equal(dest[:, 1], ref), 'C2 B33 replay')


def _projection(k, poses, moves):
    """C2 addresses plus the closest point on the movement for each nominal hit.

    The two movement coordinates are right and forward in metres (world x,y).
    World z is vertical. Four rays per tile sample axial depths 0.025:0.05:3.975.
    A ray sample in the open sweep contributes to exactly one trajectory quarter.
    """
    bank_check(moves)
    check(k.shape == (3, 3) and poses.shape == (len(poses), 4, 4)
          and np.isfinite(poses).all() and np.isfinite(k).all(), 'camera layout')
    y, x = np.indices((15, 26)).reshape(2, -1)
    r = ray(k, 32*x[:, None]+[7.5, 23.5, 7.5, 23.5],
            32*y[:, None]+[7.5, 7.5, 23.5, 23.5])
    depth = (np.arange(80)+.5)*.05
    cells = len(poses)*TILES
    q = np.zeros((34, cells, 80), dtype=np.uint8)
    segments = np.zeros((34, cells, 4), dtype=np.uint16)
    camera = np.empty((cells, 16))
    for j, t in enumerate(poses):
        rays = r @ t[:3, :3].T
        points = (rays[:, :, None, :]*depth[:, None]+t[:3, 3]).reshape(-1, 3)
        block = slice(j*TILES, (j+1)*TILES)
        camera[block, :3] = rays.mean(1)
        camera[block, 3:] = np.r_[t[:3].ravel(), (j+1)/11]
        for a, hit in enumerate(sweep(points, moves)):
            if not len(hit):
                continue
            dx, dy = moves[a]
            u = (points[hit, 0]*dx+points[hit, 1]*dy)/(dx*dx+dy*dy)
            part = np.minimum(3, (4*np.clip(u, 0., 1.)).astype(int))
            tile = j*TILES+hit//320
            np.add.at(q[a], (tile, hit % 80), 1)
            np.add.at(segments[a], (tile, part), 1)
    check(q.max() <= 4 and np.array_equal(segments.sum(2), q.sum(2)), 'ray accounting')
    return q, camera, segments


def project(k, poses, moves, budget=96):
    """Rank independently by total nominal sweep samples, ties by local tile id."""
    check(isinstance(budget, int) and 0 < budget <= MAX_CELLS, 'address budget')
    q, camera, segments = _projection(k, poses, moves)
    mass = q.sum(2, dtype=np.int64)
    legal = mass > 0
    width = legal.sum(1)
    check(np.array_equal(width > 0, USE), 'C2 candidate support')
    ids = np.full((34, budget), -1, dtype=np.int64)
    mask = np.arange(budget) < width[:, None]
    act, col = np.nonzero(mask)
    cell = np.argsort(-mass, axis=1, kind='stable')[act, col]
    ids[mask] = cell
    geo = np.zeros((*ids.shape, 16))
    query = np.zeros((*ids.shape, 80))
    segment = np.zeros((*ids.shape, 4))
    geo[mask] = camera[cell]
    query[mask] = q[act, cell]/4.
    segment[mask] = segments[act, cell]/mass[act, cell, None]
    full = np.zeros((34, MAX_CELLS), dtype=bool)
    full[:, :len(camera)] = legal
    return dict(ids=ids, mask=mask, geo=geo, q=query, segment=segment, moves=moves,
                width=width, legal=full)


def _stack(rows):
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}


def load(root, split, k=96):
    """Blind inputs. h[index] gathers [history, 34, k, 2, 2048] in B15,B33 order.

    h stores every old tile once in FP64. Index zero is padding. ids are local
    (old_slot*390 + row*26 + column) with -1 padding. All STOP positions are masked.
    """
    base = Path(root)/'outputs'
    fi, gi, keys = _panel(base, split)
    captures = _sources(base, fi, keys)
    slots = np.array([fi[key]['slots'] for key in keys])
    ends = np.r_[1, 1+np.cumsum(slots*TILES)]
    h = np.empty((ends[-1], 2, 2048))
    h[0] = 0.
    rows = []
    for i, key in enumerate(keys):
        file = key+'.npz'
        obs = _fields(base/GEOMETRY/file, gi[key]['sha'], ('K', 'poses', 'moves'))
        check(len(obs[1]) == slots[i], 'old slot alignment')
        rows.append(project(*obs, budget=k))
        _hidden(captures[key], base/FEATURE/file, fi[key], h[ends[i]:ends[i+1]])
    data = _stack(rows)
    index = np.where(data['mask'], data['ids']+ends[:-1, None, None], 0)
    return dict(data, h=h, index=index, offset=ends[:-1], slots=slots, keys=np.array(keys),
                group=np.array([gi[key]['group'] for key in keys]))


def _proof(labels, count, legal, ids, mask):
    check(labels.shape == (34,) and labels[1] == 'FREE'
          and np.isin(labels, ['BLOCK', 'FREE', 'CONTACT']).all()
          and count.shape == legal.shape and np.isfinite(count).all() and (count >= 0).all(),
          'V11 target layout')
    check(ids.shape == mask.shape and mask.dtype == bool and np.array_equal(mask, ids >= 0)
          and (ids[~mask] == -1).all() and (ids[mask] < legal.shape[1]).all(), 'tile id')
    act = np.nonzero(mask)[0]
    check(legal[act, ids[mask]].all(), 'illegal tile')
    support = count > 0
    check(not support[labels != 'BLOCK'].any(), 'support outside BLOCK')
    proof = np.zeros_like(mask)
    proof[mask] = support[act, ids[mask]]
    return dict(labels=labels, proof=proof, witness=support.any(1),
                raw_count=support.sum(1), proof_count=(support & legal).sum(1))


def _control(path, pin, legal, count):
    mask, z, s = _fields(path, pin, ('mask', 'joint', 'joint_source'))
    check(mask.dtype == bool and np.array_equal(mask, legal) and s.shape == legal.shape
          and np.isfinite(s[mask]).all() and np.isneginf(s[~mask]).all()
          and z.shape == (34,) and np.isnan(z[1]) and np.isfinite(z[USE]).all(), 'C4 inputs')
    top = np.where(USE, s.argmax(1), -1)
    risk = np.full(34, np.nan)
    risk[USE] = np.exp(-np.logaddexp(0., -z[USE]))
    hit = np.zeros(34, bool)
    hit[USE] = count[USE, top[USE]] > 0
    return dict(c4_top=top, c4_risk=risk, c4_hit=hit)


def targets(root, data, split):
    """Separate training supervision or post-seal development evaluation.

    Counts refer to distinct tiles, including those omitted by the budget. raw_count
    includes all measured supports. proof_count restricts to nominally legal tiles.
    """
    base = Path(root)/'outputs'
    fi, gi, keys = _panel(base, split)
    check(np.array_equal(data['keys'], keys) and
          np.array_equal(data['group'], [gi[i]['group'] for i in keys]), 'target split')
    if split == 'dev':
        control = _receipt(base/CONTROL, C4)['predictions']
        check(set(control) == set(keys), 'C4 development panel')
    rows = []
    for i, key in enumerate(keys):
        labels, count = _fields(base/GEOMETRY/(key+'.eval.npz'), gi[key]['evaluation'],
                                ('labels', 'count'))
        legal = data['legal'][i, :, :fi[key]['slots']*TILES]
        row = _proof(labels, count, legal, data['ids'][i], data['mask'][i])
        if split == 'dev':
            row.update(_control(base/CONTROL/(key+'.npz'), control[key], legal, count))
        rows.append(row)
    return _stack(rows)
