"""Capture old-slot H from observed RGB prefixes only, before the next movement."""
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from docs.goal.M2_EVIDENCE_ROLES.verify import archive
from experiments.E4_66C_hy.capture import (load, encode, context, restore, read, cpu, DT,
                                            tensor_sha, clock_row, telemetry, sha, store, check)
from experiments.E4_67C2_local.extract import pool

PIN = '56f53e08c1b7f8569580e61ad5a4d2c4160ecf7205e910f31df0065c3d979375'


def commits(n):
    check(n in (29, 45), 'invalid length')
    return [13] if n == 29 else [13, 29]


def snapshot(rgb, path, n):
    check(n in commits(len(rgb)) and len(path)*4 == len(rgb)+3, 'prefix')
    return rgb[:n].copy(), path[:1+n//4].copy()


def reduce_h(h, n):
    check(h.shape == (4, 30, 52, 2048) and h.dtype == DT and n in (13, 29), 'native commit')
    return pool(h[1:] if n == 13 else h, 3 if n == 13 else 4)


@torch.no_grad()
def main(out, root, cache, failure):
    import world_models.hy_worldplay as hy
    base = Path(os.environ['A'])
    check(Path(hy.__file__).resolve() == (base/'NoPeWorld-main/world_models/hy_worldplay.py').resolve(),
          'module')
    check(sha(root/'panel.json') == PIN, 'V11')
    items = json.loads((root/'panel.json').read_bytes())['inputs']
    _, fi = archive('C2', 'local', 's67c2feat1', 'index.json')
    _, gi = archive('C2', 'local', 's67c2geo3', 'index.json')
    check(len(fi) == 51 and fi.keys() == gi.keys(), 'membership')
    torch.manual_seed(453)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(torch.cuda.device_count() == 1, 'GPU')
    dev = torch.device('cuda')
    free, total = torch.cuda.mem_get_info()
    check(free >= 32000*2**20, 'admission')
    torch.cuda.set_per_process_memory_fraction(30720*2**20/total)
    t0 = time.monotonic()
    print('loading HY', free, flush=True)
    vae, vision, dit, head, text = load(hy, base, cache, dev)
    points = hy.fixed_points(453, dev)
    dit.cpu()
    del head
    torch.cuda.empty_cache()
    stage = {}
    for i in sorted(fi):
        item = items[int(i)]
        check(fi[i]['source'] == gi[i]['source'] == item['file'], 'identity')
        rgb, path, k = read(root, int(i), item)
        for n in commits(len(rgb)):
            if failure:
                raise failure[0]
            frames, view = snapshot(rgb, path, n)
            stage[i, n] = encode(hy, vae, vision, frames, dev), view, k
            print('vision', i, n, clock_row(t0), flush=True)
        del rgb, frames
    vae.cpu()
    vision.cpu()
    del vae, vision
    gc.collect()
    torch.cuda.empty_cache()
    check(len(stage) == 79, 'prefix count')
    dit.to(dev)
    index = {}
    size = 0
    for i in sorted(fi):
        chunks, parts = [], []
        for n in commits(items[int(i)]['shape'][0]):
            if failure:
                raise failure[0]
            bundle, view, k = stage.pop((i, n))
            visual = restore(bundle, dev)
            h = cpu(context(hy, dit, text, visual, view, k, dev, points))
            chunks.append(reduce_h(h, n))
            parts.append(dict(n=n, tail=tensor_sha(h), inputs=bundle[1], **clock_row(t0)))
            del visual, h, bundle
        x = np.concatenate(chunks)
        check(x.shape == (390*fi[i]['slots'], 2048) and np.isfinite(x).all(), 'output')
        p = out/(i+'.npy')
        with p.open('xb') as f:
            np.save(f, x, allow_pickle=False)
        size += p.stat().st_size
        check(size < 6*2**30, 'storage')
        index[i] = dict(source=fi[i]['source'], sha=sha(p), parts=parts)
        store(out/(i+'.json'), index[i])
        print('sealed', i, size, clock_row(t0), flush=True)
    check(not stage, 'coverage')
    store(out/'index.json', index)


if __name__ == '__main__':
    with telemetry(Path(sys.argv[1])) as failure:
        main(*map(Path, sys.argv[1:]), failure)
