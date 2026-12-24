"""HY native 13-frame histories plus independent two-slot prefix diagnostics."""
import hashlib
import numpy as np
import gc
import json
import os
from pathlib import Path
import sys
import time

import torch

from experiments.E4_66C_hy.capture import (
    read, encode, context, load, telemetry, restore, DT, sha, check, NPW, tensor_sha, clock_row)


def prefix_state(hy, dit, text, visual, path, k, device):
    """Two-slot diagnostic only. Use the unchanged HY write with an explicit tap grid."""
    z, cond, first = visual
    check(len(path) == z.shape[2] == 2, 'prefix length')
    tap = hy.TokenTap(dit.double_blocks, [33], extract=lambda out: out[0])
    try:
        with torch.autocast(device_type='cuda', dtype=DT):
            kv = hy.text_kv(dit, text['embeds'].to(device), text['mask'].to(device),
                            first, hy.no_glyphs(device), device=device, dtype=DT)
            tap.begin((2, 30, 52))
            hy.write_context(dit, kv, z, cond, torch.tensor(np.linalg.inv(path))[None],
                             torch.tensor(k)[None, None].expand(1, 2, 3, 3),
                             torch.tensor(hy.action_labels(path))[None], [0, 1],
                             device=device, dtype=DT)
            h = tap.finish()[0]
            check(h.shape == (2, 30, 52, 2048) and h.dtype == DT, 'prefix state')
            return h
    finally:
        tap.close()


@torch.no_grad()
def main(out, root, pin, cache, failed):
    import world_models.hy_worldplay as hy
    base = Path(os.environ['A'])
    check(Path(hy.__file__).resolve() == (base/NPW/'world_models/hy_worldplay.py').resolve(), 'HY')
    check(sha(root/'index.json') == pin and (root/'exit').read_text().strip() == '0', 'source')
    entries = json.loads((root/'index.json').read_bytes())
    check(len(entries) == 168, 'batch')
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
    stage, short = {}, {}
    for i, item in enumerate(entries):
        if failed:
            raise failed[0]
        rgb, path, k = read(root, i, item)
        check(hashlib.sha256(rgb[:5].tobytes()).hexdigest() == item['prefix'], 'prefix')
        if i % 7 == 0:
            short[i//7] = encode(hy, vae, vision, rgb[:5].copy(), device)
        else:
            check(entries[i-i%7]['prefix'] == item['prefix'], 'family')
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
        if i % 7 == 0:
            prior = short.pop(i//7)
            early = prefix_state(hy, dit, text, restore(prior, device), path[:2], k, device)
            pf = out/f'prefix{i//7:03d}.pt'
            with pf.open('xb') as stream:
                torch.save(early.cpu().contiguous().clone(), stream)
            prefix_hash = sha(pf)
        v = staged[0][0]
        with (out/f'z{i:03d}.pt').open('xb') as stream:
            torch.save(v.contiguous().clone(), stream)
        check(torch.equal(staged[0][1][:, :, :2], prior[0][1])
              and torch.equal(staged[0][2], prior[0][2]), 'first image conditioning')
        zdelta = v[:, :, :2].double()-prior[0][0].double()
        h = context(hy, dit, text, restore(staged, device), path, k, device, points)
        check(h.dtype == DT, 'precision')
        dest = out/f'{i:03d}.pt'
        with dest.open('xb') as stream:
            torch.save(h.detach().cpu().contiguous().clone(), stream)
        records.append(dict(file=sha(dest), tensor=tensor_sha(h), visual=staged[1],
                            prefix=prefix_hash, prefix_visual=prior[1], zmax=float(zdelta.abs().max()),
                            zrel=float(zdelta.norm()/prior[0][0].double().norm()),
                            zfile=sha(out/f'z{i:03d}.pt')))
        print('HY', i, clock_row(t0), flush=True)
    (out/'index.json').write_text(json.dumps(dict(source=pin, records=records)))


if __name__ == '__main__':
    folder, source, pin, cache = sys.argv[1:]
    with telemetry(Path(folder)) as failed:
        main(Path(folder), Path(source), pin, Path(cache), failed)
