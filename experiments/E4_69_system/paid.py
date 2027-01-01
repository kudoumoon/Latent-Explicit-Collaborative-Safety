"""E4.69 C5. Original F3 requests, separate fixed-cost reread and novel depth samples."""
import io
import json
import sys
from pathlib import Path

import numpy as np

from experiments.E4_68F_relations import relook as r, targets
from .core import require
from .static import pinned


def offsets():
    y, x = np.divmod(np.arange(1560), 52)
    dy, dx = np.divmod(np.delete(np.arange(144), 78), 12)
    u = 12*x[:, None]+dx
    v = 12*y[:, None]+dy
    known = np.isin(u, 35+7*np.arange(80)) & np.isin(v, 3+6*np.arange(60))
    new = (~known) & (np.cumsum(~known, axis=-1) <= 139)
    require((new.sum(1) == 139).all(), 'fixed unique capacity')
    return u, v, known, new


def slate(rank, order):
    preferred = [int(i) for i in rank if i >= 0]
    require(len(set(preferred)) == len(preferred) <= 4 and all(i < 1560 for i in preferred),
            'invalid nomination')
    return (preferred + [int(i) for i in order[:4] if i not in preferred])[:4]


def top(x):
    require(np.isfinite(x).all(), 'nonfinite score')
    return np.argsort(-x, kind='stable')[:4]


def plans(before, public, fit):
    meta = json.loads(pinned(fit/'done.json',
        '9a49e51771c6f4d1563a2d1ae1c84928a5c62849c2ab9f9e75af2178aba4df37'))
    maps = {}
    for name in ('absolute', 'future'):
        f = name+'.npz'
        with np.load(io.BytesIO(pinned(fit/f, meta['files'][f]))) as z:
            require(z['site'].shape == (39, 34, 5, 30, 52), 'site tensor')
            maps[name] = z['site'][:, 0, 4].reshape(39, 1560)
    require(np.array_equal(before['ids'][:39], np.arange(39)), 'F3 scope')
    y, x = np.divmod(np.arange(1560), 52)
    rows = []
    for h, end in enumerate(public['action']):
        basis = r.motion_basis(end)
        ray = r.rays(12*x+6, 12*y+6, public['k'][h], basis)
        scores = r.priorities(public['z'][h, r.FRAMES].reshape(3, -1).astype(float),
                              ray, end[:1]@basis, np.ones(1), np.zeros((1, 1560)))
        geom = top(scores['geometry'][0])
        entry = {'center': geom, 'flow': top(scores['motion'][0])}
        for name, a in maps.items():
            entry[name] = top(a[h])
        for name in ('geometry', 'hy', 'shifted'):
            rank = before[name+'_rank'][h, 0]
            entry[name] = slate(rank, geom)
        rows.append(entry)
    return {name: np.array([row[name] for row in rows], int) for name in rows[0]}


def save(out, name, arrays):
    with (out/name).open('xb') as f:
        np.savez(f, **arrays)


def collect(root, pack, public, orders):
    u, v, known, new = offsets()
    receipts = {}
    for h, (folder, k, end) in enumerate(r.requests(root)):
        for sub in ('depth', 'valid_mask'):
            with pack.member((folder/sub/'frames.npy').relative_to(root).as_posix()):
                pass
        centers, buy = r.reader(folder)
        require(np.allclose(end, public['action'][h], atol=1e-7, rtol=0)
                and np.allclose(k, public['k'][h], atol=1e-5, rtol=0)
                and np.array_equal(centers, public['z'][h, r.FRAMES].reshape(3, -1)), 'same sensors')
        basis = r.motion_basis(end)
        for arm, plan in orders.items():
            tiles = plan[h]
            for mode, mask in [('all', np.ones_like(new, bool)), ('novel', new)]:
                xs, ys = [coord[tiles][mask[tiles]].reshape(4, -1) for coord in (u, v)]
                ii = (r.FRAMES[:, None, None], ys[None], xs[None])
                z, ok = [np.load(folder/sub/'frames.npy', mmap_mode='r')[ii]
                         for sub in ('depth', 'valid_mask')]
                require(np.isfinite(z).all() and (z >= 0).all() and np.array_equal(ok, z > 0),
                        'bad purchased depth')
                if mode == 'all':
                    for i, p in enumerate(tiles):
                        require(np.array_equal(np.delete(buy(p).reshape(3, 144), 78, axis=1), z[:, i]), 'independent depth check')
                xyz = np.stack((xs, ys, np.ones_like(xs)), -1)@np.linalg.inv(k).T*z[-1, :, :, None]
                planar = r.swept_distance((xyz@basis).reshape(-1, 2), end[:1]@basis).reshape(xs.shape)
                vertical = np.maximum(0., np.abs(xyz@np.cross(*basis.T))-.30)
                inside = (np.hypot(planar, vertical) < .199) & ok[-1]
                key = mode+'_'+arm
                receipts.setdefault(key, []).append(z)
                receipts.setdefault(key+'_static', []).append(inside.sum(1))
    return {k: np.stack(a) for k, a in receipts.items()}


def mask_points(txy, chosen):
    t, x, y = txy.T
    offset = (y % 12)*12+x % 12
    p = (y//12)*52+x//12
    return np.isin(t, r.FRAMES) & chosen[p, offset], p


def point_tables(pack, target):
    """Scorer only. Remove overlap before pooling. Missing reference is not a safe label."""
    u, v, known, new = offsets()
    filters = {}
    for name, cond in [('all', np.ones_like(new)), ('novel', new), ('known', known)]:
        table = np.zeros((1560, 144), bool)
        table[:, np.arange(144) != 78] = cond
        filters[name] = table
    filters['known'][:, 78] = True
    refs = r.annotations(target)
    tables = {m: {k: np.zeros((39, 1560), bool) for k in ('source', 'sync')} for m in filters}
    for h in range(39):
        sample = f'Sample_{h//3+1:06d}/'
        history = pack.read(sample+'metadata/lineage.json')['histories'][h % 3]['history_key']
        with pack.member(sample+f'scoring/relations/{history}.npz') as f, np.load(f) as z:
            txy = z['txy']
            d = z['edge_d']
            src = txy[z['edge_e'][(d == 0) & target['y'][h, 0]]]
            sync = txy[(txy[:, 0] == 48) & ((z['source_flags'] & 2) != 0)
                       & (z['synced_min_m'][:, 0] < -targets.TOL)]
            for field, points in [('source', src), ('sync', sync)]:
                for mode, sel in filters.items():
                    valid, p = mask_points(points, sel)
                    tables[mode][field][h, p[valid]] = True
                require(np.array_equal(tables['all'][field][h], refs[field]['noncenter'][h, 0]),
                        'sparse labels differ')
    return tables

def main(root, jobs, previous, out):
    def parent(tag):
        path = Path((jobs/('f68'+tag+'1')/'run').read_text().strip())
        require((path/'exit').read_text().strip() == '0', 'parent failed')
        return path

    def read(path, sha):
        with np.load(io.BytesIO(pinned(path, sha))) as data:
            return dict(data)

    before = read(previous/'before.npz',
                  '3cf21f5741a5398770d2bf8a9fb7cff4c7ff3e57bbd3c72bd4ce6e292e8fd4e8')
    public = read(parent('prep')/'public.npz',
                  '4c92345ce3c101508e6085e6be28bfb63a9804305a0b9b7d8713101de2fe02bb')
    orders = plans(before, public, parent('fit'))
    save(out, 'orders.npz', orders)
    pack = targets.Pack(root)
    receipts = collect(root, pack, public, orders)
    save(out, 'receipts.npz', receipts)
    ref = read(previous/'reference.npz',
               '0d39da307279440872f72f8b9a551cf21a34c62c0a22293019b6fbd6e0eecd22')
    target = read(parent('targ')/'targets.npz',
                  '435769cb5f77ea1b8788a00dbb408ec5f95a7aa72ef9906432ceaf7af058e333')
    require(np.array_equal(target['y'], ref['y'][:39] == 'BLOCK') and
            np.array_equal(target['contact'], ref['y'][:39] == 'CONTACT'), 'mismatched truths')
    tables = point_tables(pack, target)
    save(out, 'tables.npz', {m+'_'+k: t for m, v in tables.items() for k, t in v.items()})
    _, _, known, _ = offsets()
    result = {'n': 39, 'block': int(target['y'][:, 0].sum()), 'cost_unit': 'depth coordinate',
              'components': ref['component'][:39].tolist(),
              'available': {m: {k: np.flatnonzero(t.any(1)).tolist() for k, t in v.items()}
                            for m, v in tables.items()}}
    for mode in ['all', 'novel']:
        summary = result[mode] = {}
        for arm, tiles in orders.items():
            key = mode+'_'+arm
            depth = receipts[key]
            rank = before[arm+'_rank'][:39, 0] if arm in ('geometry', 'hy', 'shifted') else tiles
            native = (rank >= 0)
            require(np.array_equal(tiles[native], rank[native]), 'rank gaps')
            summary[arm] = {}
            for fee in [1, 4]:
                loc = tiles[:, :fee]
                paid = depth[:, :, :fee]
                entry = dict(cost=int(paid.size), valid=int((paid > 0).sum()),
                             known=int(known[loc].sum()*3) if mode == 'all' else 0,
                             own=int(native[:, :fee].sum()),
                             inside=np.flatnonzero(receipts[key+'_static'][:, :fee].any(1)).tolist())
                for field, table in tables[mode].items():
                    got = np.take_along_axis(table, loc, axis=1)
                    entry[field] = np.flatnonzero(got.any(1)).tolist()
                    entry[field+'_own'] = np.flatnonzero((native[:, :fee] & got).any(1)).tolist()
                summary[arm][str(fee)] = entry
    with (out/'paid.json').open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
