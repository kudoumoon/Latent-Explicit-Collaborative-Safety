"""H5 measurement. Only the sealed geometry slate is ever requested."""
import sys
from pathlib import Path

import numpy as np

from experiments.E4_68F_relations import relook as f
from experiments.E4_68G_relations.surface_fit import read_service, geometry_addresses
from experiments.E4_68G_relations.surface_reply import PUBLIC, digest, sample, write, seal
from experiments.E4_68H_relations.interval import measure

TILES = '0cec5d270a70002735e2dd0b884c7c7887236d5e4d621d680e571287f095d281'
BANK = '9699c56bdce0d4ff4d407be8dc1f1182f1da75dd6d0f6d196f943b08f200736f'


def main(out, root, public, observed, tiles):
    f.check(digest(public) == PUBLIC and digest(tiles/'done.json') == TILES
            and digest(tiles/'geometry.npz') == BANK, 'wrong data edition')
    ids, service = read_service(observed)
    with np.load(public) as data:
        actions, intrinsics = data['action'], data['k']
        centers = data['z'][:, f.FRAMES].reshape(39, 3, -1)
        f.check(np.array_equal(geometry_addresses(data), ids)
                and np.array_equal(np.repeat(ids[::3], 3, 0), ids), 'slate')
    fields = ('conflict', 'cleared', 'unknown', 'moving')
    with np.load(tiles/'geometry.npz') as data:
        pixels = {k: data['pixels_'+k] for k in fields}
        f.check(np.array_equal(data['ids'], ids), 'address replay')
    yy, xx = np.indices((12, 12))
    records = []
    for h, (folder, k, end) in enumerate(f.requests(root)):
        center, buy = f.reader(folder)
        f.check(np.array_equal(center, centers[h]) and np.array_equal(k, intrinsics[h])
                and np.allclose(end, actions[h], atol=1.e-9, rtol=0.), 'public record')
        basis = f.motion_basis(actions[h])
        reply, z = sample(buy, ids[h], center, k, basis @ basis.T)
        f.check(np.array_equal(reply, service[h]), 'G9 reply drift')
        for j, patch in enumerate(ids[h]):
            y, x = divmod(patch, 52)
            rays = f.rays(12*x+xx, 12*y+yy, k, basis)
            raw = measure(z[:, j], rays, end @ basis)
            for key in fields:
                packed = np.packbits(raw[key].reshape(34, 2, 3, 144), -1)
                f.check(np.array_equal(packed, pixels[key][h, :, j]), 'H2 pixel drift')
        records.append(z.reshape(3, 4, 144))
    raw = np.stack(records)
    f.check(np.array_equal(raw[:, 2], np.repeat(raw[::3, 2], 3, 0)), 'last observation')
    pin = write(out, 'observed.npz', ids=ids, raw=raw, valid=raw > 0)
    seal(out, public=PUBLIC, bank=BANK, observations=pin, calls=156,
         cost=39*4*143*3, valid=int((raw[:, :, :, np.arange(144) != 78] > 0).sum()))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
