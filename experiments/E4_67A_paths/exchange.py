"""No labels, candidate, risk scoring, or writes to HY history across calls."""
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from experiments.E4_66C_hy.capture import (
    NPW, DT, check, sha, store, read, encode, context, cpu, atomic, clock_row,
    tensor_sha, load, restore, telemetry,
)
from .factors import ORDER, mix, changes
from .pixels import PANEL


def capture(hy, dit, text, visual, path, k, device, points):
    record = {}

    def save_tail(module, args, kwargs, output):
        if kwargs.get('ar_vision_inference') and kwargs.get('cache_vision'):
            check(kwargs['block_idx'] == 15 and 15 not in record, 'wrong tap')
            h = output[0][0]
            check(h.shape == (1560*len(path), 2048), 'B15 layout')
            record[15] = cpu(h[-6240:].reshape(4, 1560, 2048))

    handle = dit.double_blocks[15].register_forward_hook(save_tail, with_kwargs=True)
    try:
        h = context(hy, dit, text, visual, path, k, device, points)
        record[33] = cpu(h.reshape(4, 1560, 2048))
    finally:
        handle.remove()
    check(set(record) == {15, 33} and all(t.dtype == DT and torch.isfinite(t).all()
                                         for t in record.values()), 'invalid output')
    return record


@torch.no_grad()
def run(out, root, ready, pin, cache, failed):
    import world_models.hy_worldplay as hy
    base = Path(os.environ['A'])
    check(Path(hy.__file__).resolve() == (base/NPW/'world_models/hy_worldplay.py').resolve(),
          'source')
    check(sha(ready/'ready.json') == pin and (ready/'exit').read_text().strip() == '0',
          'pixel gate')
    gate = json.loads((ready/'ready.json').read_bytes())
    check(sha(root/'panel.json') == gate['panel'] == PANEL and len(gate['pairs']) == 8,
          'panel')
    inputs = json.loads((root/'panel.json').read_bytes())['inputs']
    torch.manual_seed(453)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(torch.cuda.device_count() == 1, 'visibility')
    device = torch.device('cuda')
    free, total = torch.cuda.mem_get_info()
    check(free >= int(os.environ['START_MIB'])*2**20, 'handoff')
    torch.cuda.set_per_process_memory_fraction(int(os.environ['CAP_MIB'])*2**20/total)
    start = time.monotonic()
    print('loading', free, flush=True)
    vae, vision, dit, head, text = load(hy, base, cache, device)
    points = hy.fixed_points(453, device)
    dit.cpu()
    del head
    torch.cuda.empty_cache()
    staging = []
    for pair in gate['pairs']:
        sides = []
        for item in pair['sides']:
            i = item['index']
            check(inputs[i]['file'] == item['source'], 'pair binding')
            rgb, path, k = read(root, i, inputs[i])
            batch = encode(hy, vae, vision, rgb, device)
            check(list(batch[1]) == item['visual'], 'C encoder drift')
            sides.append((batch, path, k))
            del rgb
        check(len(sides) == 2 and all(np.array_equal(a,b) for a,b in
                                      zip(sides[0][1:], sides[1][1:], strict=True)), 'camera')
        staging.append(sides)
        print('encoded', len(staging), clock_row(start), flush=True)
    vae.cpu()
    vision.cpu()
    del vae, vision
    gc.collect()
    torch.cuda.empty_cache()
    dit.to(device)
    receipts = {}
    count = 0
    for j, sides in enumerate(staging):
        src = gate['pairs'][j]['sides']
        raw = [a[0] for a in sides]
        visuals = [batch[0] for batch in raw]
        path, k = sides[0][1:]
        delta = changes(*visuals)
        native = {}
        seen = {}
        for key in ORDER:
            if failed:
                raise failed[0]
            check(shutil.disk_usage(out).free > 50*2**30, 'storage')
            if key.startswith('native'):
                staged = raw[int(key[-1])]
            else:
                v = mix(visuals, key)
                staged = (v, tuple(tensor_sha(t) for t in v))
            visual = restore(staged, device)
            row = capture(hy, dit, text, visual, path, k, device, points)
            hashes = {str(b):tensor_sha(t) for b,t in row.items()}
            if key.startswith('native'):
                side = int(key[-1])
                check(hashes['33'] == src[side]['tail'], 'C B33 drift')
                native[side] = row
            if key in ('000', '111'):
                check(all(torch.equal(t, native[int(key[0])][b]) for b,t in row.items()),
                      'identity failed')
            if staged[1] in seen:
                check(hashes == seen[staged[1]], 'non-repeatable identical input')
            seen[staged[1]] = hashes
            tag = f'{j}_{key}'
            f = out/(tag+'.pt')
            atomic(f, row)
            receipt = out/(tag+'.json')
            store(receipt, dict(pair=j, cell=key, changes=delta, inputs=staged[1], hashes=hashes,
                                sha=sha(f), bytes=f.stat().st_size, **clock_row(start)))
            receipts[tag] = sha(receipt)
            count += 1
            print('saved', count, tag, clock_row(start), flush=True)
            del visual, row
    check(count == len(receipts) == 80, 'incomplete')
    store(out/'done.json', dict(ready=pin, records=receipts))


if __name__ == '__main__':
    folder, root, ready, pin, cache = sys.argv[1:]
    with telemetry(Path(folder)) as failed:
        run(Path(folder), Path(root), Path(ready), pin, Path(cache), failed)
