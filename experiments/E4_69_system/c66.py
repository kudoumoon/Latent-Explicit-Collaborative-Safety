"""C66. Share measurements only before departure. Later requests are isolated."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from wms.action_budget import prioritize
from wms.departure import archive_rows, verify
from wms.direct_recall import nominations
from .c64_home import forecast
from .c65 import BASE, checked, require, save
from .t3_link import SEEDS, SOURCES, bands, h, proximity

FULL = list(range(624))


def columns(data, fold, rotation, motion, k):
    result = {}
    for arm, source in SOURCES.items():
        weights = np.zeros(624)
        for seed in SEEDS:
            key = f'{fold}_{seed}_{source}'
            nodes = data[key]
            mass, vote = data[key+'_mass']
            near = proximity(nodes, rotation, motion)[3:].max(0)
            weights += bands.raster(nodes[0], k, np.eye(4), mass*vote*near)
        result[arm] = prioritize([], 1., weights)[0]
    cues = nominations(json.loads(data['record'].item())['hy'])
    cols = list(dict.fromkeys(12*(v % 52)+6 for v in cues if v >= 4680))[:8]
    while len(cols) < 8:
        require(cols, 'missing discrete nomination')
        cols.append(int(np.min(abs(np.arange(624)[:, None]-cols), axis=1).argmax()))
    result['D'] = cols
    return result


def measurement(z, cols, pose, k, origin, motion):
    distances, ids = h.c.physical(z, cols, k, pose, origin, motion)
    points = {}
    for pixel in set(map(int, ids)) - {-1}:
        x, y, d = h.point(pixel, z, cols, pose, k)-origin
        points[pixel] = tuple(map(float, (x, -d, y)))
    return distances, ids, points


def match(key, t, motion, pair):
    # Independent direct calculation on raw axial depth vs V4 time intervals.
    frames = []
    candidates = set(range(t+4, 25))
    for stamp, (dist, ids, points) in zip((t-1, t), pair, strict=True):
        frames.append((stamp, {j: (int(ids[j]), points[int(ids[j])])
                               for j in range(t+4, 25) if ids[j] >= 0}))
        candidates = {j for j in candidates if dist[j]+.01+.1*(j-stamp)/24 < .199}
    ref = verify(key, motion, t, frames)
    require((ref['j'] if ref else None) == min(candidates, default=None), 'V4 mismatch')
    if ref:
        ref['distance'] = [float(item[0][ref['j']]) for item in pair]
    return ref


def pinned(tag, file):
    path = BASE/tag/(file+'.json')
    pins = json.loads((BASE/tag/'jobs.json').read_bytes())['sha256']
    return json.loads(checked(path.read_bytes(), pins[str(path)]))


def run(out, root, bank, sealed):
    prep = Path((bank/'e469prepare2/run').read_text().strip())
    content = checked((prep/'inventory.sha256').read_bytes(),
                      'da5f9b79d4654747ba25b9b2866b04be16dcc58317c6614355dada5cc3a8712b')
    inventory = {line[66:]: line[:64] for line in content.decode().splitlines()}

    def load(name):
        return np.load(io.BytesIO(checked((prep/name).read_bytes(), inventory[name])))

    pins = next(x['files'] for x in json.loads((BASE/'c53/jobs.json').read_bytes())['runs']
                if x['mode'] == 'v2')
    cases = json.loads(checked((sealed/'sealed.json').read_bytes(), pins['sealed.json']))
    ranks = {r['pair']: r['first'] for r in pinned('c65', 'rank')}
    windows = h.c.bookings(bank)
    origin_orders = {}
    directions = {}
    stream = {}
    receipts = []
    for i, zs, poses, k, motion, _, _ in h.c.series(root, bank):
        if str(i) not in cases:
            continue
        with load(f'requests/{i:03}.npz') as req:
            require(np.allclose(req['action'], req['basis']@motion)
                    and np.array_equal(k, req['k']), 'registration')
            directions[i] = req['z'][-2:]
        fold = cases[str(i)]['fold']
        core = windows[i][str(fold)][0]['core'][0]
        name = f'pred{i}.npz'
        with np.load(io.BytesIO(checked((sealed/name).read_bytes(), pins[name]))) as data:
            origin_orders[i] = columns(data, fold, poses[0, :3, :3], motion, k)
            _, fields = forecast(data, fold, poses, motion, k)
            cols = prioritize(core, 1., fields['G'][0])[0]
        stream[i] = (poses[0], motion, k, cols, poses[1], zs[1][:, cols])
        if i % 2 == 0:
            continue
        s = i//2
        with load(f'sensors/{s:03}.npz') as sensor:
            require(np.max(abs(sensor['camera_cv'][-2:]-np.eye(4))) < 1e-8
                    and np.array_equal(sensor['K_rgb'], k)
                    and np.array_equal(sensor['t_s'], np.arange(49)/24.), 'historical clock')
            relative = sensor['camera_cv'][-2:]
        depth = load(f'manager/{s:03}.npy')[-2:]
        require(depth.shape == (2, 360, 624) and np.all(np.isfinite(depth)) and (depth >= 0).all(),
                'historical depth')
        for idx in (i-1, i):
            require(np.array_equal(depth[:, 6::12, 6::12], directions[idx])
                    and np.array_equal(stream[idx][0], stream[i][0])
                    and np.array_equal(stream[idx][2], k), 'common history')
        first = ranks[s]['H']
        schemes = {r+a: (ranks[s][r], a) for r in 'HG' for a in 'HG'}
        schemes.update(RH=(ranks[s]['R'], 'H'), reverse=(first ^ 1, 'H'),
                       HX=(first, 'X'), HD=(first, 'D'))
        plans = {n: (j, origin_orders[j][a]) for n, (j, a) in schemes.items()}
        plans.update(grid=(first, []), uniform=(first, list(range(39, 624, 78))),
                     full=(first, FULL))
        for arm, (lead, cols) in plans.items():
            measured, cost = archive_rows(depth, cols)
            for idx in (lead, lead ^ 1):
                receipts.append(replay(idx, arm, lead, cols, cost, measured, relative, stream[idx]))
        for idx in (i-1, i):
            for arm in ('H', 'G', 'X', 'D'):
                cols = origin_orders[idx][arm]
                measured, cost = archive_rows(depth, cols)
                receipts.append(replay(idx, 'own'+arm, idx, cols, cost, measured,
                                       relative, stream[idx]))
            del stream[idx]
        print('pair', s, flush=True)
    require(not stream and len(receipts) == 240, 'panel')
    save(out/'plans.json', origin_orders)
    save(out/'prefix.json', receipts)


def replay(i, arm, lead, cols, cost, measured, relative, item):
    pose, motion, k, current, step, z = item
    p = pose[:3, 3]
    pair = [measurement(d, FULL, pose@ref, k, p, motion)
            for d, ref in zip(measured, relative, strict=True)]
    proof = match(f'{i}/{arm}/0', 0, motion, pair)
    if not proof:
        now = measurement(z, current, step, k, p, motion)
        proof = match(f'{i}/{arm}/1', 1, motion, (pair[1], now))
    return dict(i=i, arm=arm, lead=lead, cols=cols if len(cols)<624 else 'all',
                extra=cost, proof=proof, first=current)


def grade(out, root, bank):
    book = json.loads((out/'prefix.json').read_bytes())
    old = {x['i']: x for x in pinned('c65', 'home') if x['arm']=='fieldG' and x['width']==40}
    grades = {}
    for i, _, _, _, _, _, note in h.c.series(root, bank):
        if i not in old:
            continue
        allowed = note['issue']
        grades[i] = dict(issue=allowed, truth=note['label'])
        for x in book:
            if x['i'] != i:
                continue
            require(x['first'][32:] == old[i]['trace'][0]['extra'], 'first measurement')
            t = x['proof']['t'] if x['proof'] else old[i]['tick']
            x.update(tick=t, timely=t is not None and t+4 in allowed,
                     forward=40*(17 if t is None else t))
    save(out/'decisions.json', dict(rows=book, panel=grades))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
    grade(*map(Path, sys.argv[1:4]))
