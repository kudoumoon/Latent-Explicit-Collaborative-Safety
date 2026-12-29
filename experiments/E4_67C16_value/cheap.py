"""C16-E. Seal native low-depth decisions, then audit D's address opportunities."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_59_recheck.physical import K as LOW
from experiments.E4_67C4_safety.fixtures import Body, EPS, K, LENGTHS, distances, path
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.ray_extract import _checked, _npz
from . import controlled as d

# Source files at the C5 panel commit a8d83df08fa397e8101d40c6cdbc300acbc0cced.
SOURCES = {
    'E4_67C5_value/panel.py': 'f9a506ddc04817e0c2c2d5fb6ad76a2a321dc7acd2f795db67699615e079c9d7',
    'E4_67C4_safety/fixtures.py': '0f3d05a095f96d1e5d2501c7687126b6b1a0043b38b09283751bd31cb92976f1',
    'E4_61_exchange/scene.py': '0746080ebdef79f58736f773259acc798ecc52a7105d07fc0b794603217cc5ba'}
SCOPES = ('both', 'wide', 'anchor', 'nine')
METHODS = tuple(region + suffix for suffix in ('_8', '_8_12') for region in SCOPES)
ADDRESS = ('base', 'gaps', 'side', 'ids', 'coarse', 'affinity', 'picks', 'pose', 'axis')
REPLY = ('count', 'gap', 'pixel', 'verdict')


def calibration():
    for file, pin in SOURCES.items():
        _checked(Path(__file__).resolve().parents[1]/file, pin)
    v, u = np.indices((60, 80)).reshape(2, -1)
    rays = np.column_stack((u, v, np.ones(u.size))) @ np.linalg.inv(LOW).T
    # Independent 80x60 samples of analytic axial depth, not a resized depth map.
    f = 640*480/720
    native = np.column_stack((((u+.5)/80-.5)*832/f, ((v+.5)/60-.5)*480/f, np.ones(u.size)))
    rgb = np.column_stack(((u+.5)*832/80-.5, (v+.5)*480/60-.5, np.ones(u.size)))
    require(np.allclose(rays, native, rtol=0., atol=1.e-14)
            and np.allclose(rays @ K.T, rgb, rtol=0., atol=1.e-12), 'C5 native rays')
    return rays


def tiles(points, pose):
    """Bin only for the local ablations. Every native sample enters the full scan."""
    camera = (points-pose[:3, 3]) @ pose[:3, :3]
    front = camera[:, 2] > 0
    uvz = camera[front] @ K.T
    x, y = ((uvz[:, :2]/uvz[:, 2:]+.5)//32).T
    inside = (0 <= x) & (x < 26) & (0 <= y) & (y < 15)
    tile = np.full(len(points), -1, np.int16)
    tile[front] = np.where(inside, 26*y+x, -1)
    return tile


def measure(depth, poses, axes, rays, side, ids):
    require(depth.shape == (5, 60, 80) and np.isfinite(depth).all() and depth.min() > 0
            and poses.shape == (5, 4, 4) and np.isfinite(poses).all()
            and np.allclose(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3], np.eye(3))
            and np.allclose(np.linalg.det(poses[:, :3, :3]), 1.)
            and np.array_equal(poses[-1, :3, 3], [0., 0., 1.])
            and axes.shape == (2, 2) and np.allclose(np.linalg.norm(axes, axis=1), 1),
            'C5 metric frame')
    points = (depth.reshape(5, -1, 1)*rays) @ poses[:, :3, :3].transpose(0, 2, 1)
    points += poses[:, None, :3, 3]
    gaps = np.stack([[distances(points.reshape(-1, 3), path(axis, length), Body.half)-Body.radius
                      for length in LENGTHS] for axis in axes]).reshape(2, 3, 5, -1).transpose(2, 0, 1, 3)
    hit = gaps < -EPS
    tile = np.stack([tiles(p, poses[0]) for p in points])
    coarse = np.stack([((tile == k)[:, None] & hit[:, side]).sum(-1) for k in ids], axis=1)
    return dict(full=hit.sum(-1), coarse=coarse, gap=gaps.min(-1), pixel=gaps.argmin(-1),
                hit_bits=np.packbits(hit, axis=-1), tile=tile)


def decide(base, side, full, coarse):
    """Two time windows. Only a strict measured witness can add rejection."""
    require(base.shape == (2, 3) and np.isin(base, d.OUTCOMES).all() and side in (0, 1)
            and full.shape == (5, 2, 3) and coarse.shape == (5, 9, 3)
            and (coarse >= 0).all() and (full >= 0).all()
            and (coarse.sum(1) <= full[:, side]).all(), 'low depth counts')
    choices = []
    for end in (1, 5):
        both = full[:end].sum(0)
        local = coarse[:end].sum(0)
        choices.append(both)
        for counts in (both[side], local[4], local.sum(0)):
            single = np.zeros_like(both)
            single[side] = counts
            choices.append(single)
    return np.where(np.stack(choices) > 0, 'REJECT', base)


def blind(panel, geo, rays):
    rows = json.loads(geo.read('features.json'))
    entries = json.loads(panel.read('index.json'))
    require(len(rows) == len(entries) == d.N
            and json.loads(geo.read('index.json'))['features'] == geo.pins['features.json'],
            'C5 prefixes')
    results = []
    for i, (row, entry) in enumerate(zip(rows, entries, strict=True)):
        name = f'{i:03d}.npz'
        require(entry['file'] == panel.pins['numeric/'+name], 'C5 camera digest')
        cam = panel.numeric('numeric/'+name, ('camera_cv', 'K_rgb', 't_s', 'rgb'))
        obs = panel.numeric(name, ('axes', 'dep', 'loc', 'old'))
        poses = cam['camera_cv']
        require(np.array_equal(cam['K_rgb'], K) and np.array_equal(cam['t_s'], np.arange(13)/24)
                and poses.shape == (13, 4, 4) and np.array_equal(poses[4], poses[8])
                and np.array_equal(obs['loc'], row['loc']), 'C5 camera registration')
        base = np.array([[q['decision'] for q in arm] for arm in row['query']])
        gaps = np.array([arm[-1]['gap'] for arm in row['query']])
        side = int(gaps.argmax())
        ids = d.slate(obs['loc'][side])
        m = measure(obs['dep'][8:], poses[8:], obs['axes'], rays, side, ids)
        verdict = decide(base, side, m['full'], m['coarse'])
        results.append(dict(**m, side=side, ids=ids, gaps=gaps, base=base, pose=poses[8],
                            axis=obs['axes'][side], verdict=verdict))
    return {k: np.stack([r[k] for r in results]) for k in results[0]}


def tied(coarse, passed):
    """Maximise first the number of supported passed lengths, then their point count."""
    counts = coarse[:, passed]
    supported = (counts > 0).sum(1)
    best = supported == supported.max()
    return best & (counts.sum(1) == counts.sum(1)[best].max())


def diagnostic(panel, a, replies):
    from experiments.E4_67C4_safety.witness import read_tile
    bank, ties = [], []
    for i, side in enumerate(a['side']):
        ids, picks = a['ids'][i], a['picks'][i]
        passed = a['base'][i, side] == 'PASS'
        coarse = a['coarse'][i]
        top = tied(coarse[0], passed)
        require(np.array_equal(picks, d.select(ids, coarse, passed, a['affinity'][i]))
                and np.isin(picks[3:], ids[top]).all(), 'D tie rule')
        ties.append(top)
        image = panel.numeric(f'new{i:03d}.npz', ('fresh',))['fresh']
        require(image.shape == (480, 832), 'high depth shape')
        records = []
        for address in ids:
            y, x = divmod(int(address), 26)
            tile = image[32*y:32*y+32, 32*x:32*x+32]
            require(np.isfinite(tile).all() and tile.min() > 0, 'high depth')
            records.append(read_tile(image, address, a['pose'][i], a['axis'][i]))
        bank.append(records)
    scan = {k: np.array([[r[k] for r in row] for row in bank]) for k in ('count', 'gap', 'pixel')}
    require(np.array_equal(scan['count'] > 0, scan['gap'] < -EPS), 'scan threshold')
    position = (a['picks'][:, :, None] == a['ids'][:, None]).argmax(-1)
    for key, values in scan.items():
        require(np.array_equal(values[np.arange(d.N)[:, None], position], replies[key]),
                'D scan mismatch '+key)
    actual = np.stack([d.decide(b, s, c) for b, s, c in
                       zip(a['base'], a['side'], replies['count'], strict=True)])
    require(np.array_equal(actual, replies['verdict']), 'D verdicts')
    return dict(**scan, top=np.stack(ties))


def opportunities(missed, side, scan, geometry):
    """Separate per-action ceilings from the best shared choice per history."""
    selected = side[:, None, None] == np.arange(2)[None, :, None]
    hit = (scan['count'] > 0)[:, :, None, :] & selected[:, None]
    top = scan['top'][:, :, None, None]
    available, can = hit.any(1), (hit & top).any(1)
    avoid = (~hit & top).any(1)
    fixed = geometry == 'REJECT'
    require(not (missed & fixed & ~can).any(), 'geometry outside top set')
    buckets = dict(other_side=~selected, outside_nine=selected & ~available,
                   outside_top=available & ~can, possible_gain=can & ~fixed,
                   possible_loss=can & fixed & avoid, forced_fix=can & fixed & ~avoid)
    masks = {name: missed & test for name, test in buckets.items()}
    require(np.array_equal(sum(m.astype(int) for m in masks.values()), missed), 'partition')
    correction = (hit & missed[:, None]).sum((2, 3))
    return dict(actions={name: int(m.sum()) for name, m in masks.items()},
                selected=int((selected & missed).sum()), nine_union=int((available & missed).sum()),
                top_union=int((can & missed).sum()), shared_nine_max=int(correction.max(1).sum()),
                shared_top_max=int(np.where(scan['top'], correction, 0).max(1).sum()),
                shared_top_min=int(np.where(scan['top'], correction, 4).min(1).sum()),
                tied_histories=int((scan['top'].sum(1) > 1).sum()),
                cases=[dict(i=int(i), side=int(s), length=LENGTHS[j], bucket=name)
                       for name, mask in masks.items() for i, s, j in np.argwhere(mask)])


def summary(y, low, scan, replies):
    truth, base, group = y['truth'], low['base'], y['group']
    missed = (truth == 'PENETRATION') & (base == 'PASS')
    high = dict(zip(d.METHODS, replies['verdict'].swapaxes(0, 1), strict=True))
    opportunity = opportunities(missed, low['side'], scan, high['geometry'])
    results, compare, examples = {}, {}, {}
    for name, final in zip(METHODS, low['verdict'].swapaxes(0, 1), strict=True):
        row = d.counts(truth, base, final)
        fixed = missed & (final == 'REJECT')
        row.update(fixed_histories=int(fixed.any((1, 2)).sum()),
                   fixed_layouts=len(np.unique(group[fixed.any((1, 2))])),
                   by_family=[int(fixed[group//4 == f].sum()) for f in range(6)])
        results[name] = row
        compare[name] = {k: d.paired(truth, final, v, group) for k, v in high.items()}
        examples[name] = {}
        for label, mask in [('fixed', fixed), ('residual', missed & ~fixed),
                            ('harm', (truth != 'PENETRATION') & (final == 'REJECT'))]:
            first = np.argwhere(mask)[:1]
            examples[name][label] = [dict(i=int(i), side=int(s), length=LENGTHS[j],
                                           truth=str(truth[i, s, j])) for i, s, j in first]
    all_fixed = missed & np.stack([v == 'REJECT' for v in high.values()]).any(0)
    scan_verdict = base.copy()
    selected = np.arange(len(base)), low['side']
    scan_verdict[selected] = np.where((scan['count'] > 0).any(1), 'REJECT', base[selected])
    return dict(histories=d.N, layouts=24, families=6, lengths=LENGTHS,
                V3=d.counts(truth, base, base), results=results, examples=examples,
                low_vs_D=compare, D_union=int(all_fixed.sum()),
                D_union_missed_by_low={k: int((all_fixed & (v == 'PASS')).sum())
                                       for k, v in zip(METHODS, low['verdict'].swapaxes(0, 1),
                                                       strict=True)},
                opportunities=opportunity, scan9=d.counts(truth, base, scan_verdict),
                D_vs_geometry={k: d.paired(truth, v, high['geometry'], group)
                               for k, v in high.items()},
                per_history=dict(native_samples=[4800, 24000], low_extra_high_pixels=0,
                                 D_high_pixels=1024, scan_high_pixels=9216))


def main(out, root, control, pin):
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    rays = calibration()
    panel, geo = (d.Archive(root, k) for k in ('panel', 'geo'))
    low = blind(panel, geo, rays)
    first = d.seal(out/'low.npz', low)
    low = _npz(out/'low.npz', first, low)
    meta = json.loads(_checked(control/'done.json', pin))
    require((control/'exit').read_text().strip() == '0' and meta['script'] == digest(d.__file__)
            and meta['parents'] == json.loads(json.dumps(d.RUNS)), 'D lineage')
    a = _npz(control/'addresses.npz', meta['addresses'], ADDRESS)
    require(all(np.array_equal(a[k], low[k]) for k in ('base', 'side', 'ids', 'pose', 'axis',
                                                       'gaps', 'coarse')), 'blind alignment with D')
    replies = _npz(control/'decisions.npz', meta['decisions'], REPLY)
    scan = diagnostic(panel, a, replies)
    second = d.seal(out/'scan.npz', scan)
    scan = _npz(out/'scan.npz', second, scan)
    y = d.labels(panel, geo, d.Archive(root, 'audit'), a, replies)
    report = d.summary(dict(**a, **replies, **y))
    require(json.loads(_checked(control/'summary.json', meta['summary'])) == json.loads(
        json.dumps(report)), 'D score reproduction')
    private = d.seal(out/'private.npz', dict(**y, low_methods=np.array(METHODS),
                                             D_methods=np.array(d.METHODS), D_verdict=replies['verdict']))
    result = summary(y, low, scan, replies)
    dump(out/'done.json', dict(script=digest(__file__), parents=d.RUNS, D=pin, sources=SOURCES,
                               low=first, scan=second, private=private, K_low=LOW.tolist(),
                               summary=dump(out/'summary.json', result)))
    print(result['results'], flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
