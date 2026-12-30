"""Physical service for G9. Unordered training tiles and paid inference tiles stay separate.

Replies are two apparent quarter-second changes on the public movement plane,
averaged over all 143 noncentres, together with their common valid fraction.
Only sealed geometry, point and update address sequences can enter inference.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as f
from .feedback import digest, flags, seal
from .tickets import read
from .compare import PUBLIC
from .switches import REPLIES

POLICIES = ('geometry', 'point', 'update')
TICKETS = 'a77600ce9384487295be1e26801c70d14861cabd468a7983484920826f4a7759'
PIXELS = np.arange(144) != 78


def reduce_tiles(tiles, rays):
    """tiles [3, B, 12, 12], projected rays [B,12,12,3] in camera axes."""
    f.check(tiles.shape == (3, len(rays), 12, 12) and rays.shape[1:] == (12, 12, 3)
            and (tiles >= 0).all() and np.isfinite(tiles).all() and np.isfinite(rays).all(),
            'tile values or rays')
    depth = tiles.reshape(3, len(rays), 144)[:, :, PIXELS]
    ray = rays.reshape(len(rays), 144, 3)[:, PIXELS]
    valid = (depth > 0).all(0)
    delta = np.diff(depth.astype(float), axis=0) * valid[None]
    flow = (delta[..., None]*ray[None]).mean(2).transpose(1, 0, 2).reshape(len(rays), 6)
    return np.column_stack((flow, valid.mean(-1)))


def addresses(file):
    f.check(digest(file) == TICKETS, 'locked G4 tickets')
    rows = read(file)
    result = {}
    for method in POLICIES:
        records = [r for r in rows if r['method'] == method]
        f.check([(int(r['h']), int(r['rank']), int(r['d'])) for r in records] ==
                [(h, j+1, d) for h, j, d in np.ndindex(39, 4, 34)], 'ticket order')
        grid = np.array([int(r['patch']) for r in records]).reshape(39, 4, 34)
        ids = grid[:, :, 0]
        f.check((ids[..., None] == grid).all() and (ids >= 0).all() and
                (ids < f.PATCHES).all() and (np.diff(np.sort(ids, axis=1)) > 0).all(),
                'ticket sharing and distinct addresses')
        result[method] = ids
    geo = result['geometry']
    f.check(np.array_equal(geo, np.repeat(geo[::3], 3, 0)), 'common geometry')
    return result


def sample(buy, ids, center, k, plane):
    y, x = np.divmod(ids[:, None, None], 52)
    yy, xx = np.indices((12, 12))
    tiles = np.stack([buy(int(i)) for i in ids], axis=1)
    f.check(np.array_equal(tiles[:, :, 6, 6], center[:, ids]), 'tile center')
    rays = f.rays(12*x+xx, 12*y+yy, k, plane)
    return reduce_tiles(tiles, rays), tiles


def write(out, name, **fields):
    path = out/name
    with path.open('xb') as fp:
        np.savez(fp, **fields)
    return digest(path)


def main(out, root, public, replies, tickets):
    f.check(digest(public) == PUBLIC and digest(replies) == REPLIES, 'F3 inputs')
    fixed = addresses(tickets)
    with np.load(public, allow_pickle=False) as data:
        action, kin = data['action'], data['k']
        depth = data['z'][:, f.FRAMES].reshape(39, 3, -1)
    inputs = f.requests(root)  # verifies fixed measurement cameras and clock
    paid = {k: [] for k in POLICIES}
    # Replay each sealed policy independently. Recompute physical flags to check
    # that tile, camera, candidate and observation order still agree.
    confirmed = []
    for h, (folder, k, end) in enumerate(inputs):
        center, buy = f.reader(folder)
        f.check(np.array_equal(center, depth[h]) and np.array_equal(k, kin[h])
                and np.allclose(end, action[h], atol=1.e-9, rtol=0.), 'observation order')
        basis = f.motion_basis(action[h])
        plane = basis @ basis.T
        cy, cx = np.divmod(np.arange(f.PATCHES), 52)
        rays = f.rays(12*cx+6, 12*cy+6, k, basis)
        hints = f.priorities(center, rays, action[h] @ basis, np.zeros(34),
                             np.zeros((34, f.PATCHES)))
        chosen = []
        for _ in range(f.FEE):
            chosen.append(f.choose('geometry', hints, chosen, None, None)[0])
        f.check(np.array_equal(chosen, fixed['geometry'][h]), 'query depends on hidden data')
        yy, xx = np.indices((12, 12))
        for method, addresses_ in fixed.items():
            ids = addresses_[h]
            values, tiles = sample(buy, ids, center, k, plane)
            paid[method].append(values)
            for j, p in enumerate(ids):
                y, x = divmod(p, 52)
                ray = f.rays(12*x+xx, 12*y+yy, k, basis)
                conflict = f.review(tiles[:, j], ray, end @ basis)
                confirmed.append((h, p, flags(tiles[:, j], conflict)))
    files = {}
    for method, seq in paid.items():
        name = 'paid_'+method+'.npz'
        files[name] = write(out, name, ids=fixed[method], observed=np.stack(seq))
    # Offline verification and supervision only. The dense targets never select a query.
    with np.load(replies, allow_pickle=False) as bank:
        for key in ('hit', 'refute', 'gap', 'missing', 'border'):
            truth = bank[key]
            for h, p, obs in confirmed:
                f.check(np.array_equal(obs[key], truth[h, :, p]), 'physical flag mismatch')
    counts = []
    for h, (folder, k, _) in enumerate(inputs):
        center, buy = f.reader(folder)
        basis = f.motion_basis(action[h])
        plane = basis @ basis.T
        response = np.concatenate([sample(buy, np.arange(i, i+52), center, k, plane)[0]
                                   for i in range(0, f.PATCHES, 52)])
        for key, ids in fixed.items():
            f.check(np.array_equal(response[ids[h]], paid[key][h]), 'service discrepancy')
        counts.append(int((response[:, -1] > 0).sum()))
        name = f'obs_{h:02d}.npz'
        files[name] = write(out, name, response=response)
    seal(out, files=files, history_support=counts, public=PUBLIC, replies=REPLIES,
         tickets=TICKETS, policies={k: dict(tickets=156, samples=66924,
             missing=int((np.asarray(v)[..., -1] == 0).sum()),
             partial=int(((np.asarray(v)[..., -1] < 1) & (np.asarray(v)[..., -1] > 0)).sum()))
             for k, v in paid.items()}, extra_depth_offline=39*f.PATCHES*3*143,
         scope='F3 train. Depth change and coverage of a fixed ray bundle. Not material velocity.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
