"""A68. Re-observe C5, verifying every frozen B33 before admitting either layer."""
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch

INPUT = "4ca09d91c1ac1c70586fa48748e5d1058984f362d4b9b62b10a26cd8722e0ffe"
PREVIOUS = "17144c7ddf9fd052c7287d23e6b1735e77c5164aac3a1501497675a75e49307d"


def tiles(h, index):
    # The two temporal slots are jointly contextualized, never independent frames.
    return (h[1:3].reshape(2, 15, 2, 26, 2, -1).permute(1, 3, 2, 4, 0, 5)
            .reshape(390, 4, 2, -1)[index])


@torch.no_grad()
def main(out, outputs, cache, bank, failed):
    from experiments.E4_66C_hy.capture import (
        read, encode, load, restore, sha, check, NPW, tensor_sha, clock_row)
    from experiments.E4_67A_paths.exchange import capture
    from experiments.E4_67C11_value.intake import dump
    from experiments.E4_67C26_update import segments as s
    root = outputs/'E4_67C5_value/run_20261224_195315_715282'
    prev = outputs/'E4_67C5_value/run_20261224_195412_975302'
    pin = INPUT
    check(sha(prev/'index.json') == PREVIOUS and (prev/'exit').read_text().strip() == '0', 'previous')
    old = json.loads((prev/'index.json').read_bytes())
    check(old['source'] == INPUT and len(old['records']) == 168, 'previous batch')
    x, meta = s.fit.observations(bank, s.CACHE)
    ids, = s.fit.cf.b.select(bank/'panel.npz', meta['panel'], ('ids',))
    check(ids.shape == (168, 2, 9) and ids.min() >= 0 and ids.max() < 390, 'tile addresses')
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
    records, pairs = [], []
    for i, ref in enumerate(old['records']):
        if failed:
            raise failed[0]
        staged, path, k = stage.pop(i)
        check(list(staged[1]) == ref['visual'], 'visual')
        paired = capture(hy, dit, text, restore(staged, device), path, k, device, points)
        b33 = tensor_sha(paired[33].reshape(4, 30, 52, 2048))
        check(b33 == ref['tensor'], f'B33 {i}')
        dest = out/f'b15_{i:03d}.pt'
        with dest.open('xb') as fd:
            torch.save(paired[15].contiguous().clone(), fd)
        pair = torch.stack([tiles(paired[j], ids[i]) for j in (15, 33)], -2)
        pooled = pair[..., 1, :].double().mean(2).reshape(18, 2, 2048)
        check(torch.equal(pooled, torch.as_tensor(x['h'][i])), f'C25 address {i}')
        pairs.append(pair)
        records.append(dict(i=i, b33=b33, visual=ref['visual'], b15=sha(dest),
                            tensor=tensor_sha(paired[15])))
        print('HY', i, clock_row(t0), flush=True)
    with (out/'raw.pt').open('xb') as fd:
        torch.save(dict(h=torch.stack(pairs), ids=torch.as_tensor(ids)), fd)
    return dict(bank=s.CACHE, input=pin, previous=PREVIOUS, raw=sha(out/'raw.pt'),
                index=dump(out/'index.json', records), verified=len(records))


if __name__ == '__main__':
    folder, outputs, cache, bank = map(Path, sys.argv[1:])
    from experiments.E4_66C_hy.capture import telemetry
    with telemetry(folder) as failed:
        receipt = main(folder, outputs, cache, bank, failed)
    if failed:
        raise failed[0]
    from experiments.E4_67C11_value.intake import dump
    dump(folder/'done.json', receipt)
