"""Frozen HY B33 extraction. No access to simulation events, depths or truth."""
import gc
import json
import os
from pathlib import Path
import sys
import time

import torch

from experiments.E4_66C_hy.capture import (
    read, encode, context, load, telemetry, restore, DT, sha, check, NPW, tensor_sha, clock_row)


@torch.no_grad()
def main(out, root, pin, cache, failed):
    import world_models.hy_worldplay as hy
    base = Path(os.environ['A'])
    check(Path(hy.__file__).resolve() == (base/NPW/'world_models/hy_worldplay.py').resolve(), 'HY')
    check(sha(root/'index.json') == pin and (root/'exit').read_text().strip() == '0', 'source')
    entries = json.loads((root/'index.json').read_bytes())
    check(len(entries) == 108, 'batch')
    torch.manual_seed(453)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(torch.cuda.device_count() == 1, 'visibility')
    device = torch.device('cuda')
    free, total = torch.cuda.mem_get_info()
    check(free >= int(os.environ['START_MIB'])*2**20, 'handoff size')
    torch.cuda.set_per_process_memory_fraction(int(os.environ['CAP_MIB'])*2**20/total)
    t0 = time.monotonic()
    print('load', free, flush=True)
    vae, vision, dit, head, text = load(hy, base, cache, device)
    points = hy.fixed_points(453, device)
    dit.cpu()
    torch.cuda.empty_cache()
    stage = {}
    for i, item in enumerate(entries):
        if failed:
            raise failed[0]
        rgb, path, k = read(root, i, item)
        stage[i] = encode(hy, vae, vision, rgb, device), path, k
        if i % 10 == 0:
            print('VAE', i, clock_row(t0), flush=True)
    vae.cpu()
    vision.cpu()
    del vae, vision
    gc.collect()
    torch.cuda.empty_cache()
    dit.to(device)
    records = []
    for i in range(len(entries)):
        if failed:
            raise failed[0]
        staged, path, k = stage.pop(i)
        h = context(hy, dit, text, restore(staged, device), path, k, device, points)
        check(h.dtype == DT, 'precision')
        dest = out/f'{i:03d}.pt'
        with dest.open('xb') as stream:
            torch.save(h.detach().cpu().contiguous().clone(), stream)
        records.append(dict(file=sha(dest), tensor=tensor_sha(h), visual=staged[1]))
        print('HY', i, clock_row(t0), flush=True)
    (out/'index.json').write_text(json.dumps(dict(source=pin, records=records)))


if __name__ == '__main__':
    folder, source, pin, cache = sys.argv[1:]
    with telemetry(Path(folder)) as failed:
        main(Path(folder), Path(source), pin, Path(cache), failed)
