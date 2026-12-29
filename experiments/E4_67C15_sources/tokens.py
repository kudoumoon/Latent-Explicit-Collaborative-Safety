"""Extract complete C9 address features and control features at frozen C14 anchors."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.ray_extract import admission, CAL, KEYS, _npz, _state, PINS
from experiments.E4_67C11_value.paired_check import _calibration, _xyz
from experiments.E4_67C14_relations import affinity as a, transport

FIELD = '6d213d51e8e49fffd0b8b59fdf2af14745a19b1c019dfe9bfb9f0db19a9af2d0'
MOVE = '6559b4343c48996e48fbd397d687abf0b192b0173623f80625593ccf4bb4256b'
NAMES = ('H', 'shift', 'shuffle', 'Z', 'rgb', 'address')
DIMS = (2048, 2048, 2048, 32, 864, 10)


def layout(ids):
    slot, cell = np.divmod(ids, a.CELLS)
    row, col = np.divmod(cell, a.COLS)
    require(ids.shape == (144,) and np.array_equal(slot, np.repeat(np.arange(12), 12))
            and len(np.unique(ids)) == 144, 'anchor slots')
    return slot, row, col


def gather(tensor, slot, row, col):
    return tensor[slot, row, col].double().numpy()


def extract(args):
    import torch
    from experiments.E4_67C10_evidence.field import rgb_visual
    job, ids, points, actions, out = args
    file = job.key+'.npz'
    x = _npz(job.prep/'geo'/file, job.geo, (*CAL, 'depth_m', 'actions_m'))
    y = _npz(job.prep/'vision'/file, job.vision, (*CAL, 'rgb'))
    require(all(np.array_equal(x[k], y[k]) for k in CAL)
            and np.array_equal(actions, x['actions_m']), 'C14 cameras or actions')
    k, pose, _ = _calibration(*(x[name] for name in CAL))
    slot, row, col = layout(ids)
    t, v, u = slot*4, row*12+6, col*12+6
    depth = x['depth_m'][t, v, u].astype(float)
    xyz = _xyz(k, pose, t, v, u, depth)
    require((depth > 0).all() and np.array_equal(xyz, points), 'C14 point replay')
    p = _state(job, k)
    h = p['H']
    rgb = rgb_visual(torch.from_numpy(y['rgb']))
    rx, ry = (u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1]
    ray = np.stack((rx, ry, np.ones_like(rx)), -1)
    world = np.einsum('...ij,...j->...i', pose[t, :3, :3], ray)
    data = dict(H=gather(h, slot, row, col), shift=gather(h, slot, row, (col+26)%52),
                shuffle=gather(h, a.ORDER[slot], row, col), Z=gather(p['Z'], slot, row, col),
                rgb=gather(rgb, slot, row, col),
                address=np.column_stack((slot/12., row/30., col/52., rx, ry,
                                         depth/(1.+depth), 1./depth, world)))
    for name, n in zip(NAMES, DIMS):
        arr = data[name]
        require(arr.shape == (144, n) and arr.dtype == np.float64 and np.isfinite(arr).all(), name)
    with (out/file).open('xb') as f:
        np.savez(f, ids=ids, **data)
    return job.key, digest(out/file)


def main(out, bank, prep, pilot, full):
    x = transport.read_bank(bank, FIELD)
    require(x['valid'].all(), 'every nomination measured')
    _, jobs = admission(prep, pilot, full)
    args = [(job, x['id'][i], x['xyz'][i], x['actions'][i], out) for i, job in enumerate(jobs)]
    records = {}
    with ProcessPoolExecutor(4, initializer=a.init, mp_context=mp.get_context('spawn')) as pool:
        for key, pin in pool.map(extract, args):
            records[key] = pin
            if len(records) % 40 == 0:
                print('histories', len(records), flush=True)
    require(tuple(records) == KEYS, 'roster')
    dump(out/'done.json', dict(bank=FIELD, pins=PINS, records=records, dims=dict(zip(NAMES, DIMS))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
