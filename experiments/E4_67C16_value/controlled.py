"""C16-D. One local reread per C5 prefix. Freeze addresses, then verdicts, then score."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C4_safety.fixtures import Body, EPS, K, LENGTHS, distances, path
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.ray_extract import _checked, _npz

# C5 and C8-H runs.csv entries, pinned independently of the working directory.
RUNS = {
    'panel': ('E4_67C5_value/run_20261224_195315_715282',
              '70b4586ddd7f32894b046b31a2b0547ed96e38bb719fec8d187e665e436b884d'),
    'hy': ('E4_67C5_value/run_20261224_195412_975302',
           '04fb1dfe5a37e2ed03c4f2565af47b1c6e97012679bc19c184ec410b1a710a45'),
    'geo': ('E4_67C5_value/run_20261224_195441_365143',
            'bac9a2ff7bae31a2c5f4403810b929827bec78dbd4002e8cd549b0f9bb6a7ef0'),
    'audit': ('E4_67C8H_validity/run_20261226_111121_112824',
              '38bce6a126838d31b33a33ac533091cafface45bcaf430b747c8be23a5bf2a75')}
N = 168
Y = ('PENETRATION', 'FREE', 'CONTACT')
OUTCOMES = ('REJECT', 'PASS', 'UNKNOWN')
METHODS = ('anchor', 'geometry', 'recent', 'rgb', 'Z', 'H', 'shift_H',
           'rgb_Z', 'rgb_H', 'rgb_shift_H')
DY, DX = np.indices((3, 3)).reshape(2, -1)-1


class Archive:
    def __init__(self, root, key):
        run, pin = RUNS[key]
        self.folder = root/run
        lines = _checked(self.folder/'manifest.sha256', pin).decode().splitlines()
        self.pins = {name: sha for sha, name in (line.split(maxsplit=1) for line in lines)}
        require(len(lines) == len(self.pins) and self.read('exit').strip() == b'0', key)

    def read(self, name):
        return _checked(self.folder/name, self.pins[name])

    def numeric(self, name, keys):
        return _npz(self.folder/name, self.pins[name], keys)


def seal(file, arrays):
    with file.open('xb') as f:
        np.savez_compressed(f, **arrays)
    pin = digest(file)
    print(file.name, pin, flush=True)
    return pin


def slate(anchor):
    row, col = divmod(int(anchor), 26)
    require(1 <= row < 14 and 1 <= col < 25, 'C5 anchor outside interior')
    return anchor+26*DY+DX


def unproject(u, v, d, pose):
    uv = np.column_stack((u.ravel(), v.ravel(), np.ones(d.size)))
    return (uv @ np.linalg.inv(K).T*d.reshape(-1, 1)) @ pose[:3, :3].T + pose[:3, 3]


def support(points, axis, length):
    return distances(points, path(axis, length), Body.half)-Body.radius < -EPS


def coarse(depth, poses, axis, ids):
    """Observed low-resolution points at 8 and 8..12, binned in the frame-8 grid."""
    v, u = np.indices((60, 80))
    u, v = (u+.5)*832/80-.5, (v+.5)*480/60-.5
    hits = np.zeros((5, 9, len(LENGTHS)), int)
    for t, (d, pose) in enumerate(zip(depth, poses, strict=True)):
        points = unproject(u, v, d, pose)
        camera = (points-poses[0, :3, 3]) @ poses[0, :3, :3]
        front = camera[:, 2] > 0
        pixels = camera[front] @ K.T
        tiles = np.floor((pixels[:, :2]/pixels[:, 2:]+.5)/32).astype(int)
        x, y = tiles.T
        seen = (0 <= x) & (x < 26) & (0 <= y) & (y < 15)
        for j, length in enumerate(LENGTHS):
            use = seen & support(points[front], axis, length)
            hits[t, :, j] = np.bincount(26*y[use]+x[use], minlength=390)[ids]
    return hits


def template(weights, pair):
    """Local channel contrast associated with old supported area, no fitted coefficients."""
    require(pair.shape[:3] == (2, 6, 6) and weights.shape == (6, 6), 'template shape')
    a, b = pair.reshape(2, 36, -1).astype(float)
    direction = (weights.reshape(-1)-weights.mean()) @ (a-a.mean(0))
    score = (b-b.mean(0)) @ direction
    return score.reshape(3, 2, 3, 2).mean((1, 3)).ravel()


def affinities(old, pose, axis, ids, rgb, h, z):
    row, col = divmod(int(ids[0]), 26)
    v, u = np.indices((96, 96))
    v, u = v+32*row, u+32*col
    xyz = unproject(u, v, old[v, u], pose)
    mask = support(xyz, axis, LENGTHS[-1]).reshape(96, 96)
    require(mask[32:64, 32:64].any(), 'missing old evidence')
    weights = mask.reshape(6, 16, 6, 16).mean((1, 3))
    colors = rgb[:, v, u].reshape(2, 6, 16, 6, 16, 3).mean((2, 4))
    region = np.s_[:, 2*row:2*row+6, 2*col:2*col+6]
    return np.stack([template(weights, x) for x in (colors, z[region], h[region])])


def rank(scores):
    require(scores.shape == (9,) and np.isfinite(scores).all(), 'invalid affinity')
    delta = scores[:, None]-scores[None, :]
    return (delta > 0).sum(1)+.5*(delta == 0).sum(1)


def select(ids, hits, passed, affinity):
    """Visual scores only break ties in low-resolution support for passed lengths."""
    require(np.array_equal(ids, slate(ids[4])) and hits.shape == (5, 9, 3)
            and passed.shape == (3,) and passed.dtype == bool, 'policy inputs')
    rgb, z, h = map(rank, affinity)
    shift = np.roll(h.reshape(3, 3), 1, axis=1).ravel()
    signals = (rgb, z, h, shift, rgb+z, rgb+h, rgb+shift)

    def best(counts, visual):
        counts = counts[:, passed]
        order = np.lexsort((ids, DX**2+DY**2, -visual, -counts.sum(1),
                            -(counts > 0).sum(1)))
        return ids[order[0]]

    neutral = np.zeros(9)
    return np.array([ids[4], best(hits[0], neutral), best(hits.sum(0), neutral),
                     *(best(hits[0], x) for x in signals)])


def plan(row, cam, obs, h, z):
    poses, axes, loc = cam['camera_cv'], obs['axes'], obs['loc']
    require(np.array_equal(loc, row['loc']) and np.array_equal(poses[4], poses[8])
            and np.array_equal(cam['K_rgb'], K) and poses.shape == (13, 4, 4)
            and axes.shape == (2, 2) and np.allclose(np.linalg.norm(axes, axis=1), 1)
            and np.array_equal(cam['t_s'], np.arange(13)/24), 'registration')
    require(cam['rgb'].shape == (13, 480, 832, 3) and cam['rgb'].dtype == np.uint8
            and obs['dep'].shape == (13, 60, 80) and obs['old'].shape == (480, 832)
            and all(np.isfinite(a).all() and a.min() > 0 for a in (obs['dep'], obs['old'])),
            'observations')
    base = np.array([[q['decision'] for q in arm] for arm in row['query']])
    gaps = np.array([arm[-1]['gap'] for arm in row['query']])
    require(base.shape == (2, 3) and np.isin(base, OUTCOMES).all() and np.isfinite(gaps).all()
            and np.array_equal(gaps, [v['wide'] for v in row['simple']]), 'C5 queries')
    side = int(gaps.argmax())
    ids = slate(loc[side])
    hits = coarse(obs['dep'][8:], poses[8:], axes[side], ids)
    scores = affinities(obs['old'], poses[4], axes[side], ids, cam['rgb'][[4, 8]], h, z)
    picks = select(ids, hits, base[side] == 'PASS', scores)
    return dict(side=side, base=base, gaps=gaps, ids=ids, coarse=hits, affinity=scores,
                picks=picks, pose=poses[8], axis=axes[side])


def blind(panel, geo, hy):
    from experiments.E4_67C5_value.signals import tensor
    entries = json.loads(panel.read('index.json'))
    images = json.loads(hy.read('index.json'))
    states = json.loads(geo.read('features.json'))
    require(len(entries) == len(states) == len(images['records']) == N
            and images['source'] == panel.pins['index.json']
            and json.loads(geo.read('index.json'))['features'] == geo.pins['features.json'],
            'C5 registration')
    plans = []
    for i, (entry, row, rec) in enumerate(zip(entries, states, images['records'], strict=True)):
        name = f'{i:03d}.npz'
        require(entry['file'] == panel.pins['numeric/'+name]
                and rec['file'] == hy.pins[f'{i:03d}.pt']
                and rec['zfile'] == hy.pins[f'z{i:03d}.pt'], 'C5 feature pins')
        cam = panel.numeric('numeric/'+name, ('rgb', 'camera_cv', 'K_rgb', 't_s'))
        obs = panel.numeric(name, ('dep', 'old', 'axes', 'loc'))
        h = tensor(hy.folder/f'{i:03d}.pt', rec['file'], (4, 30, 52, 2048))
        z = tensor(hy.folder/f'z{i:03d}.pt', rec['zfile'], (1, 32, 4, 30, 52))
        plans.append(plan(row, cam, obs, h[1:3].float().numpy(),
                          z[0, :, 1:3].permute(1, 2, 3, 0).float().numpy()))
    return {k: np.stack([item[k] for item in plans]) for k in plans[0]}


def decide(base, side, counts):
    require(np.isin(base, OUTCOMES).all() and side in (0, 1)
            and (counts >= 0).all() and (counts <= 1024).all(), 'tile verdict')
    result = np.repeat(base[None].astype('<U7'), len(counts), axis=0)
    result[:, side] = np.where(counts > 0, 'REJECT', base[side])
    return result


def reread(panel, a):
    from experiments.E4_67C4_safety.witness import read_tile
    shape = (N, len(METHODS), len(LENGTHS))
    counts, gap, pixel = np.empty(shape, int), np.empty(shape), np.empty(shape, int)
    verdict = []
    for i, (base, side, ids, picks) in enumerate(zip(a['base'], a['side'], a['ids'], a['picks'],
                                                       strict=True)):
        require(np.isin(picks, ids).all() and picks[0] == ids[4], 'unsealed query')
        image = panel.numeric(f'new{i:03d}.npz', ('fresh',))['fresh']
        require(image.shape == (480, 832), 'depth grid')
        for j, address in enumerate(picks):
            y, x = divmod(int(address), 26)
            tile = image[32*y:32*y+32, 32*x:32*x+32]
            require(np.isfinite(tile).all() and tile.min() > 0, 'invalid observation')
            r = read_tile(image, address, a['pose'][i], a['axis'][i])
            counts[i, j], gap[i, j], pixel[i, j] = r['count'], r['gap'], r['pixel']
        verdict.append(decide(base, side, counts[i]))
    require(np.array_equal(counts > 0, gap < -EPS), 'strict penetration')
    return dict(verdict=np.stack(verdict), count=counts, gap=gap, pixel=pixel)


def labels(panel, geo, audit, a, d):
    """Only called after sealing all policies' action decisions."""
    records = json.loads(panel.read('panel.json'))
    targets = json.loads(geo.read('labels.json'))
    reference = json.loads(audit.read('dynamic.json'))['visible']
    require(len(records) == len(targets) == N and len(reference) == N*6, 'C5 and C8-H sizes')
    truth, group, event = [], [], []
    for i, (r, t) in enumerate(zip(records, targets, strict=True)):
        side = a['side'][i]
        require(r['i'] == i and r['group'] == t['group'] == i//7 and r['event'] == t['event']
                and r['obs'] == panel.pins[f'{i:03d}.npz']
                and r['audit'] == panel.pins[f'new{i:03d}.npz']
                and t['truth'] == r['y'] and t['tiles'][side]['count'] == d['count'][i, 0].tolist(),
                'C5 alignment')
        truth.append(r['y'])
        group.append(r['group'])
        event.append(r['event'])
        for s in (0, 1):
            for j in range(3):
                v = reference[i*6+s*3+j]
                require((v['i'], v['side'], v['j'], v['group'], v['event'], v['truth'])
                        == (i, s, j, r['group'], r['event'], r['y'][s][j])
                        and v['decisions']['V3'] == a['base'][i, s, j]
                        and v['signals']['tile'] == t['tiles'][s]['count'][j]
                        and (s != side or v['decisions']['tile'] == d['verdict'][i, 0, s, j]),
                        'C8-H alignment')
    require(np.isin(truth, Y).all(), 'unexpected ground truth')
    return dict(truth=np.array(truth), group=np.array(group), event=np.array(event))


def counts(truth, base, final):
    require(truth.shape == base.shape == final.shape and np.isin(final, OUTCOMES).all()
            and ((final == base) | (final == 'REJECT')).all(), 'invalid decision change')
    danger = truth == 'PENETRATION'
    normal = ~danger
    passed = final == 'PASS'
    return dict(actions=int(truth.size), unsafe_pass=int((danger & passed).sum()),
                fixed=int((danger & (base == 'PASS') & (final == 'REJECT')).sum()),
                normal_pass=int((normal & passed).sum()),
                normal_reject=int((normal & (final == 'REJECT')).sum()),
                unknown=int((final == 'UNKNOWN').sum()),
                table={y+'_'+v: int(((truth == y) & (final == v)).sum())
                       for y in Y for v in OUTCOMES})


def paired(truth, left, right, group):
    """Per-action changes and their layout concentration. No IID assumption."""
    danger = truth == 'PENETRATION'
    plus = (left == 'REJECT') & (right == 'PASS')
    minus = (right == 'REJECT') & (left == 'PASS')
    won, lost = danger & plus, danger & minus
    net = (won.astype(int)-lost).sum((1, 2))
    return dict(fixed=int(won.sum()), lost=int(lost.sum()), normal_gained=int((~danger & minus).sum()),
                normal_lost=int((~danger & plus).sum()),
                by_layout=np.bincount(group, weights=net, minlength=24).astype(int).tolist(),
                by_family=np.bincount(group//4, weights=net, minlength=6).astype(int).tolist())


def example(mask, raw, index):
    where = np.argwhere(mask)
    if len(where) == 0:
        return None
    i, s, j = map(int, where[0])
    return dict(i=i, side=s, length=LENGTHS[j], truth=str(raw['truth'][i, s, j]),
                selected_side=int(raw['side'][i]), anchor=int(raw['ids'][i, 4]),
                pick=int(raw['picks'][i, index]), before=str(raw['base'][i, s, j]),
                after=str(raw['verdict'][i, index, s, j]),
                points_on_selected_side=int(raw['count'][i, index, j]))


def summary(raw):
    truth, base, group = raw['truth'], raw['base'], raw['group']
    result = {'V3': counts(truth, base, base)}
    compare, cases = {}, {}
    verdicts = dict(zip(METHODS, raw['verdict'].swapaxes(0, 1), strict=True))
    for k, (name, final) in enumerate(verdicts.items()):
        row = counts(truth, base, final)
        changed = raw['picks'][:, k] != raw['ids'][:, 4]
        fixed = (truth == 'PENETRATION') & (base == 'PASS') & (final == 'REJECT')
        row.update(moved=int(changed.sum()), queries=N, fixed_histories=int(fixed.any((1, 2)).sum()),
                   fixed_layouts=len(np.unique(group[fixed.any((1, 2))])),
                   by_family=[int(fixed[group//4 == f].sum()) for f in range(6)])
        cases[name] = dict(fixed=example(fixed, raw, k),
                           residual=example((truth == 'PENETRATION') & (final == 'PASS'), raw, k),
                           harm=example((truth != 'PENETRATION') & (final == 'REJECT'), raw, k),
                           extra=example(fixed & (verdicts['anchor'] == 'PASS'), raw, k))
        result[name] = row
    for name in ('H', 'rgb_H'):
        compare[name] = {}
        for other, final in verdicts.items():
            if other != name:
                delta = paired(truth, verdicts[name], final, group)
                delta['address_changes'] = int((raw['picks'][:, METHODS.index(name)]
                                                != raw['picks'][:, METHODS.index(other)]).sum())
                compare[name][other] = delta
    prior = result['V3']['table']
    require([prior[y+'_PASS'] for y in Y] == [28, 568, 44]
            and prior['PENETRATION_REJECT'] == 368 and result['anchor']['fixed'] == 24
            and result['anchor']['normal_pass'] == 612, 'C5 frozen controls')
    return dict(histories=N, layouts=24, families=6, lengths=LENGTHS, methods=METHODS,
                pixels_per_query=1024, results=result, compare=compare, examples=cases)


def main(out, root):
    import torch
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    torch.set_num_threads(1)
    panel, geo, hy = (Archive(root, key) for key in ('panel', 'geo', 'hy'))
    address = blind(panel, geo, hy)
    first = seal(out/'addresses.npz', address)
    a = _npz(out/'addresses.npz', first, address)
    decisions = reread(panel, a)
    second = seal(out/'decisions.npz', decisions)
    d = _npz(out/'decisions.npz', second, decisions)
    y = labels(panel, geo, Archive(root, 'audit'), a, d)
    raw = dict(**a, **d, **y, methods=np.array(METHODS))
    private = seal(out/'private.npz', raw)
    report = summary(raw)
    dump(out/'done.json', dict(script=digest(__file__), parents=RUNS, addresses=first,
                               decisions=second, private=private,
                               summary=dump(out/'summary.json', report)))
    print(report['results'], flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
