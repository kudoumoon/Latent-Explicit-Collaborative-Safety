"""Recover archived HY sequences. Natural clips are sealed before reading future pixels."""
from itertools import product
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from experiments.E4_15_revisit import run as old
from experiments.E4_29_increment.run import (KEYS, SEEDS, SIDES, WORLDS, SHAPE, bits, check,
                                              digest, ledgers, read, table, write)


def encode(vae, rgb):
    return old.encode(vae, old.normalize(rgb)).to(old.DT)


def decode(vae, z):
    check(z.dtype == torch.bfloat16 and z.shape[2] in (4, 8), 'latent shape')
    x = z / vae.config.scaling_factor
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        y = vae.decode(x, return_dict=False, generator=None)[0]
    check(y.shape == (1, 3, 4*z.shape[2]-3, 480, 832) and torch.isfinite(y).all().item(),
          'invalid decoded sequence')
    return y


def history(vae, previous, seed, world):
    rgb, info = old.read(old.PANEL/'past'/f'{seed}_{world}.npz', 13)
    record = previous[seed, world]
    check(all(record[k] == v for k, v in info.items()), 'past changed')
    z = encode(vae, rgb)
    check(old.digest(z) == record['z'], 'encoded past mismatch')
    return rgb, z, old.digest(decode(vae, z))


def endpoint(path, event):
    pin = event['saved']['final']
    check(pin['dtype'] == 'torch.bfloat16' and pin['native'] == event['trace'][-1]['after']
          and len(event['trace']) == 4, 'endpoint lineage')
    arr = read(path, SHAPE, np.float32, pin['digest'])
    check(digest(arr) == pin['array'], 'endpoint array')
    z = torch.from_numpy(arr).to(old.DT)
    check(old.digest(z) == pin['native'] and np.array_equal(z.float().numpy(), arr),
          'endpoint must round trip exactly')
    return z[None].cuda()


def store(root, name, array):
    path = root/name
    tmp = path.with_suffix('.part')
    check(not path.exists(), 'duplicate clip')
    with tmp.open('xb') as f:
        np.save(f, array, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    check(tmp.stat().st_size < 82_000_000, 'clip size')
    pin = digest(tmp.read_bytes())
    tmp.rename(path)
    return pin


def save_decoded(vae, root, key, z, prefix, previous):
    seed, world, side, n = key
    start = time.monotonic()
    y = decode(vae, z)
    check(old.digest(y[:, :, :13]) == prefix, 'past depends on future')
    stage = 'natural' if n is not None else 'roundtrip'
    name = f'{stage}_{seed}_{world}_{side}_{n}.npy'
    video = (y[:, :, 12:] / 2 + .5).clamp(0, 1).cpu().float()
    arr = video[0].permute(1, 2, 3, 0).contiguous().numpy()
    pin = store(root, name, arr)
    row = dict(seed=seed, world=world, side=side, n=n, stage=stage, prefix=prefix,
               past=previous[seed, world]['z'], z=old.digest(z), y=old.digest(y),
               dtype=str(y.dtype), file=name, file_sha256=pin, rgb=digest(arr),
               seconds=time.monotonic()-start)
    old.log(**row)
    return row


def seal(root, stage, rows, expected):
    keys = [(r['seed'], r['world'], r['side'], r['n']) for r in rows]
    check(keys == list(expected), 'clip census')
    name = stage+'.jsonl'
    write(root, name, rows)
    pin = digest((root/name).read_bytes())
    old.log(stage='sealed', ledger=name, count=len(keys), sha256=pin)
    return pin


@torch.no_grad()
def main():
    start = time.monotonic()
    root = Path(os.environ['E4_OUT'])
    check(not any(root.iterdir()) and shutil.disk_usage(root).free >= 40*2**30, 'output space')
    torch.manual_seed(402)
    old.initialize()
    first, last = ledgers()
    previous = table(first, 'encode', 'seed world')
    targets = table(first, 'target', 'seed side bit')
    final = table([r for r in last if r.get('arm') == 'final'], 'query', 'seed world side n')
    check(set(final) == set(KEYS) and len(previous) == 48 and len(targets) == 48, 'ledger counts')
    folder = Path(os.environ['E418'])
    vae = old.load_vae()
    check(vae.config.scaling_factor == 1.03682 and vae.config.shift_factor is None
          and not vae.use_temporal_tiling and not vae.use_spatial_tiling, 'native VAE')
    old.log(stage='begin', seed=402, torch=torch.__version__, torch_cuda=torch.version.cuda,
            vae='fp32', autocast='fp16', buffer='bf16', scaling=vae.config.scaling_factor)
    natural = []
    prefixes = {}
    for seed, world in product(SEEDS, WORLDS):
        _, past, prefix = history(vae, previous, seed, world)
        prefixes[seed, world] = (past.cpu(), prefix)
        for side, n in product(SIDES, (0, 1)):
            key = seed, world, side, n
            end = endpoint(folder/f'final_{seed}_{world}_{side}_{n}.npy', final[key])
            z = torch.cat((past, end), dim=2)
            natural.append(save_decoded(vae, root, key, z, prefix, previous))
    natural_pin = seal(root, 'natural', natural, KEYS)

    # Only the following evaluator reads the continuation of a reference.
    controls = []
    for seed, world in product(SEEDS, WORLDS):
        past, prefix = prefixes[seed, world]
        rgb, info = old.read(old.PANEL/'past'/f'{seed}_{world}.npz', 13)
        check(info['rgb'] == previous[seed, world]['rgb'], 'history changed')
        for side in SIDES:
            bit = bits(world, side)
            ref, sensor = old.read(old.PANEL/'future'/f'{seed}_{side}_{bit}.npz', 17)
            recorded = targets[seed, side, bit]
            check(all(recorded[k] == v for k, v in sensor.items())
                  and np.array_equal(ref[0], rgb[-1]), 'reference changed')
            z = encode(vae, np.concatenate([rgb, ref[1:]], axis=0))
            check(old.digest(z[:, :, :4]) == old.digest(past), 'encoding changed past')
            controls.append(save_decoded(vae, root, (seed, world, side, None), z, prefix, previous))
    control_pin = seal(root, 'roundtrip', controls, product(SEEDS, WORLDS, SIDES, [None]))
    check(natural_pin == digest((root/'natural.jsonl').read_bytes()), 'natural ledger changed')
    summary = dict(natural=natural_pin, roundtrip=control_pin, clips=len(natural)+len(controls),
                   allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                   bytes=sum(f.stat().st_size for f in root.glob('*.npy')), seconds=time.monotonic()-start)
    write(root, 'capture.json', summary)
    old.log(stage='end', **summary)


if __name__ == '__main__':
    main()
