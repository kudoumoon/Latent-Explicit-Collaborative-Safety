"""E4.68-F. One 49-frame observed HY context per history, before action proposals."""
import gc
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import NPW, check, digest, sha, store
from experiments.E4_53_segment.capture import DT, atomic, clock_row, load, telemetry, tensor_sha
from experiments.E4_66C_hy.capture import context, cpu, encode, restore


from experiments.E4_67C9_motion.capture import read


def manifest(root, pin, start, end):
    data = (root/'index.json').read_bytes()
    check(digest(data) == pin and (start, end) == (0, 39), 'numeric manifest or slice')
    entries = json.loads(data)
    check(set(entries) == {f'{i:03d}' for i in range(end)}
          and all(re.fullmatch('[0-9a-f]{64}', p) for p in entries.values()), 'roster')
    return entries


def collect(dit, write, z, pilot):
    """Read the native output in a non-mutating hook. Verify against the official tap."""
    reference = cpu(write()) if pilot else None
    blocks = {}
    layers = (9, 21, 33)

    def after(mod, args, kwargs, output):
        if kwargs.get('ar_vision_inference') and kwargs.get('cache_vision'):
            idx = kwargs['block_idx']
            check(idx in layers and idx not in blocks, 'unexpected write')
            check(output[0].shape == (1, 13*30*52, 2048), 'HY tokens')
            blocks[idx] = cpu(output[0][0]).view(13, 30, 52, 2048)

    handles = [dit.double_blocks[i].register_forward_hook(after, with_kwargs=True) for i in layers]
    try:
        tail = cpu(write())
    finally:
        for handle in handles:
            handle.remove()
    check(tuple(blocks) == layers and (reference is None or torch.equal(reference, tail)), 'tap drift')
    h = blocks[33]
    check(z.shape == (1, 32, 13, 30, 52) and h.dtype == z.dtype == tail.dtype == DT
          and z.device.type == 'cpu' and torch.equal(h[-4:], tail), 'latent or tail')
    check(torch.isfinite(z).all() and all(v.dtype == DT and torch.isfinite(v).all() for v in blocks.values()), 'nonfinite features')
    return {'B9': blocks[9], 'B21': blocks[21], 'H': h, 'Z': z[0].permute(1, 2, 3, 0).contiguous()}


@torch.no_grad()
def main(out, root, pin, cache, start, end, failed):
    import world_models.hy_worldplay as hy
    base = Path(os.environ['A'])
    check(Path(hy.__file__).resolve() == (base/NPW/'world_models/hy_worldplay.py').resolve(),
          'adapter path')
    jobs = manifest(root, pin, start, end)
    check(not (out/'done.json').exists() and all(not (out/(i+suffix)).exists() for i in jobs
          for suffix in ('.partial', '.pt', '.json')), 'output exists')
    check(shutil.disk_usage(out).free > 50*2**30+len(jobs)*245*2**20, 'disk reserve')
    torch.manual_seed(453)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(torch.cuda.device_count() == 1, 'device binding')
    device = torch.device('cuda')
    free, total = torch.cuda.mem_get_info()
    cap, required = (int(os.environ[k])*2**20 for k in ('CAP_MIB', 'START_MIB'))
    check(0 < cap <= required <= free, 'admission')
    torch.cuda.set_per_process_memory_fraction(cap/total)
    t0 = time.monotonic()
    print('loading', start, end, free, cap, flush=True)
    vae, vision, dit, head, text = load(hy, base, cache, device)
    points = hy.fixed_points(453, device)
    dit.cpu()
    del head
    torch.cuda.empty_cache()
    stage = {}
    for i, source in jobs.items():
        if failed:
            raise failed[0]
        frames, path, k = read(root/(i+'.npz'), source)
        stage[i] = encode(hy, vae, vision, frames, device), path, k
        print('vision', i, clock_row(t0), flush=True)
        del frames
    vae.cpu()
    vision.cpu()
    del vae, vision
    gc.collect()
    torch.cuda.empty_cache()
    dit.to(device)
    records = {}
    size = 0
    for i, source in jobs.items():
        if failed:
            raise failed[0]
        check(shutil.disk_usage(out).free > 50*2**30, 'disk reserve')
        bundle, path, k = stage.pop(i)
        visual = restore(bundle, device)
        args = (hy, dit, text, visual, path, k, device, points)
        pilot = i == '000'
        state = collect(dit, lambda: context(*args), bundle[0][0], pilot)
        dest = out/(i+'.pt')
        atomic(dest, state)
        size += dest.stat().st_size
        meta = out/(i+'.json')
        store(meta, dict(index=i, source=source, slots=13, frame_ids=list(range(0, 49, 4)),
                         model_k=k.tolist(), visual=bundle[1], native_repeat=pilot,
                         tail=tensor_sha(state['H'][-4:]), sha=sha(dest),
                         bytes=dest.stat().st_size, **clock_row(t0)))
        records[i] = sha(meta)
        print('sealed', i, len(records), size, clock_row(t0), flush=True)
        del visual, args, bundle, state
    check(not stage and records.keys() == jobs.keys(), 'incomplete records')
    store(out/'done.json', dict(input=pin, start=start, end=end, records=records, bytes=size))


if __name__ == '__main__':
    folder, source, pin, cache, start, end = sys.argv[1:]
    with telemetry(Path(folder)) as failure:
        main(Path(folder), Path(source), pin, Path(cache), int(start), int(end), failure)
