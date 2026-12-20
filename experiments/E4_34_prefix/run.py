"""Only the crossed cells. No E4.30 files, reference images or target geometry."""
from itertools import product
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from experiments.E4_15_revisit import run as old
from experiments.E4_29_increment.run import (KEYS, SEEDS, SHAPE, SIDES, WORLDS, bits, check,
                                              digest, ledgers, read, table, write)
from experiments.E4_30_decode.run import decode, endpoint, store
from .pair import toggle


def prefix(folder, seed, world, events):
    a = read(folder/f'vae_{seed}_{world}.npy', SHAPE, np.uint16)
    check(digest(a) == events[seed, world]['z'], 'prefix pin')
    return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)[None].cuda()


@torch.no_grad()
def main():
    start = time.monotonic()
    root = Path(os.environ['E4_OUT'])
    check(not any(root.iterdir()) and shutil.disk_usage(root).free >= 25*2**30, 'disk')
    torch.manual_seed(402)
    old.initialize()
    initial, later = ledgers()
    enc = table(initial, 'encode', 'seed world')
    final = table([r for r in later if r.get('arm') == 'final'], 'query', 'seed world side n')
    first = table(initial, 'query', 'seed world side n')
    check(set(first) == set(final) == set(KEYS) and len(enc) == 48, 'ledger count')
    features, folder = Path(os.environ['FEATURES']), Path(os.environ['E418'])
    vae = old.load_vae()
    check(vae.config.scaling_factor == 1.03682 and vae.config.shift_factor is None and
          not vae.use_temporal_tiling and not vae.use_spatial_tiling, 'native VAE')
    old.log(stage='begin', seed=402, torch=torch.__version__, cuda=torch.version.cuda,
            vae='fp32', autocast='fp16', buffer='bf16', scaling=vae.config.scaling_factor)
    results = []
    cache = {(s, w): prefix(features, s, w, enc).cpu() for s, w in product(SEEDS, WORLDS)}
    for seed, world in product(SEEDS, WORLDS):
        past = cache[seed, world].cuda()
        prefix_hash = old.digest(decode(vae, past))
        for side, n in product(SIDES, (0, 1)):
            begin = time.monotonic()
            source = toggle(world, side)
            a, b = (seed, world, side, n), (seed, source, side, n)
            check(all(first[a][k] == first[b][k] for k in
                      ('noise', 'noise_seed', 'input', 'view_x', 'code', 'text'))
                  and enc[seed, world]['last'] == enc[seed, source]['last']
                  and enc[seed, world]['initial'] == enc[seed, source]['initial']
                  and enc[seed, world]['vision'] == enc[seed, source]['vision']
                  and final[b]['trace'][0]['before'] == first[b]['noise']
                  and final[b]['trace'][0]['velocity'] == first[b]['hashes']['output'],
                  'unmatched source')
            end = endpoint(folder/f'final_{seed}_{source}_{side}_{n}.npy', final[b])
            own = endpoint(folder/f'final_{seed}_{world}_{side}_{n}.npy', final[a])
            natural_a = old.digest(torch.cat((past, own), dim=2))
            natural_b = old.digest(torch.cat((cache[seed, source].cuda(), end), dim=2))
            z = torch.cat((past, end), dim=2)
            y = decode(vae, z)
            check(old.digest(y[:, :, :13]) == prefix_hash, 'prefix does not match')
            video = (y[:, :, 12:]/2+.5).clamp(0, 1).cpu().float()
            arr = video[0].permute(1, 2, 3, 0).contiguous().numpy()
            name = f'crossed_{seed}_{world}_{side}_{n}.npy'
            pin = store(root, name, arr)
            row = dict(stage='crossed', seed=seed, world=world, source=source, side=side, n=n,
                       a=bits(world, side), b=bits(source, side),
                       opposite=bits(world, SIDES[1-SIDES.index(side)]),
                       natural_a=natural_a, natural_b=natural_b,
                       prefix=prefix_hash, past=old.digest(past), end=old.digest(end),
                       z=old.digest(z), y=old.digest(y), dtype=str(y.dtype), file=name, file_sha256=pin,
                       rgb=digest(arr), seconds=time.monotonic()-begin)
            results.append(row)
            old.log(**row)
    check([(r['seed'], r['world'], r['side'], r['n']) for r in results] == list(KEYS), 'census')
    write(root, 'crossed.jsonl', results)
    stats = dict(crossed=digest((root/'crossed.jsonl').read_bytes()), clips=len(results),
                 allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                 seconds=time.monotonic()-start, bytes=sum(f.stat().st_size for f in root.glob('*.npy')))
    write(root, 'capture.json', stats)
    old.log(stage='end', **stats)


if __name__ == '__main__':
    main()
