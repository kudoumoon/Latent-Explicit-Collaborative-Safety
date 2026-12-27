"""C13-B1. Blind feature bank. No labels, no fitted C13 model."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.ray_extract import _npz, CAL, KEYS, PINS
from experiments.E4_67C11_value.intake import digest, dump
from . import motion, content


def init(writer):
    import torch
    global NETS
    torch.set_num_threads(1)
    NETS = content.load_weights(writer)


def one(pair):
    job, out = pair
    p = job.key+'.npz'
    geo = _npz(job.prep/'geo'/p, job.geo, (*CAL, 'depth_m', 'actions_m'))
    a = geo['actions_m']
    f = content.extract(job, NETS, a)
    b = motion.motion(geo)
    other = motion.motion(dict(geo, actions_m=a[::-1]))
    require(all(np.array_equal(b[k], other[k][::-1]) and np.isfinite(b[k]).all()
                for k in b), 'motion order')
    source = motion.estimates(geo)
    with (out/p).open('xb') as file:
        np.savez(file, actions=a, **f, **b)
    with (out/'points'/p).open('xb') as file:
        np.savez(file, **source)
    return job.key, [digest(out/p), digest(out/'points'/p)]


def main(out, prep, pilot, full, writer):
    _, jobs = content.admission(prep, pilot, full)
    (out/'points').mkdir()
    bank = {}
    with ProcessPoolExecutor(4, mp_context=mp.get_context('spawn'),
                             initializer=init, initargs=(writer,)) as pool:
        for k, row in pool.map(one, [(job, out) for job in jobs]):
            bank[k] = row
            if len(bank) % 20 == 0:
                print(len(bank), flush=True)
    require(tuple(bank) == KEYS, 'bank order')
    dump(out/'done.json', dict(pins=PINS, writer=digest(writer/'done.json'), records=bank))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
