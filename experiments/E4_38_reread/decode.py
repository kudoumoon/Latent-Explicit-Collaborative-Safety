"""Verify every replay and endpoint before decoding new E4.38 trajectories."""
from itertools import product
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from experiments.E4_29_increment.run import (KEYS, SEEDS, SHAPE, check, digest, ledgers,
                                              read, table, write)
from experiments.E4_30_decode.score import load_capture
from .routes import cases, plans, read_requests

FIELDS = ('seed', 'world', 'side', 'n', 'arm')


def generation_shard(folder, pin, prompt):
    check((folder.parent/'exit').read_text().strip() == '0', 'generation exit')
    raw = (folder/'seal.json').read_bytes()
    check(digest(raw) == pin, 'generation seal')
    seal = json.loads(raw)
    body = (folder/'generations.jsonl').read_bytes()
    check(digest(body) == seal['generations'], 'generation manifest')
    rows = list(map(json.loads, body.splitlines()))
    events = list(map(json.loads, (folder/'events.jsonl').read_bytes().splitlines()))
    check(len(rows) == seal['rows'] == 64 and events and events[-1] == dict(stage='end', **seal)
          and [r for r in events if r.get('stage') == 'generation'] == rows, 'generation events')
    check(seal['routes'] == os.environ['ROUTES_PIN'] and seal['prompt_hash'] == prompt,
          'generation inputs')
    files = {r['file'] for r in rows if r['alias'] is None}
    check(len(files) == seal['endpoints'] and files == {p.name for p in folder.glob('final_*.npy')},
          'endpoint census')
    return seal['shard'], rows, folder


def endpoint(folder, event, key, first, final):
    name = 'final_'+'_'.join(map(str, key))+'.npy'
    trace, pin = event['trace'], event['saved']['final']
    check(event['file'] == name and len(trace) == 4 and pin['dtype'] == 'torch.bfloat16'
          and trace[0]['input'] == first['input'] and trace[0]['before'] == first['noise']
          and trace[-1]['after'] == pin['native'], f'endpoint lineage {key}')
    hashes = event['hashes']
    check(hashes.keys() == first['hashes'].keys() and hashes['output'] == trace[0]['velocity']
          and all(hashes[k] == first['hashes'][k] for k in ('0', '13')), f'first step {key}')
    for i, (step, ref) in enumerate(zip(trace, final['trace'], strict=True)):
        check(step.keys() == ref.keys() and all(step[k] == ref[k] for k in ('i', 't', 'velocity_dtype'))
              and (i == 0 or step['before'] == trace[i-1]['after']), f'trace chain {key}')
    if key[-1] == 'native':
        check(trace == final['trace'] and pin == final['saved']['final']
              and hashes == first['hashes'], f'native replay {key}')
    x = read(folder/name, SHAPE, np.float32, pin['digest'])
    # E4.18 saves BF16 as exact FP32 values. Reject any lost bits before packing.
    bits = x.view(np.uint32)
    check(digest(x) == pin['array'] and np.isfinite(x).all() and not (bits & 65535).any(),
          f'endpoint precision {key}')
    packed = (bits >> 16).astype(np.uint16)
    check(digest(packed) == pin['native'], f'endpoint BF16 {key}')
    return packed


def prepare(part, shards, natural):
    """Keep the checked BF16 inputs in RAM so no endpoint is reopened during capture."""
    check(part in ('0', '1') and len(shards) == 3, 'decode partition')
    seeds = SEEDS[6*int(part):6*int(part)+6]
    requests = read_requests()
    initial, later = ledgers()
    enc = table(initial, 'encode', 'seed world')
    first = table(initial, 'query', 'seed world side n')
    final = table([r for r in later if r.get('arm') == 'final'], 'query', 'seed world side n')
    check(set(first) == set(final) == set(KEYS) and len(enc) == 48, 'replay ledgers')
    features = Path(os.environ['FEATURES'])
    check((features.parent/'exit').read_text().strip() == '0', 'feature exit')
    prompt, = [r['prompt_hash'] for r in initial if r.get('stage') == 'end']
    parts = [generation_shard(Path(folder), pin, prompt) for folder, pin in shards]
    jobs = []
    for i, (shard, rows, folder) in enumerate(sorted(parts, key=lambda p: p[0])):
        check(shard == 3*int(part)+i, 'generation partition')
        events = iter(rows)
        for case in cases(seeds[2*i:2*i+2]):
            seed, world, side = case
            past = read(features/f'vae_{seed}_{world}.npy', SHAPE, np.uint16)
            past_pin = digest(past)
            check(past_pin == enc[seed, world]['z'], 'E4.27 past')
            for n, op in product((0, 1), plans(requests[case])):
                request = (*case, n)
                key = (*request, op['arm'])
                event = next(events)
                check(tuple(event[k] for k in FIELDS) == key
                      and type(event['seed']) is type(event['n']) is int
                      and event['operator'] == op['operator'] and event['alias'] == op['alias'],
                      f'generation request {key}')
                row = dict(zip(FIELDS, key), alias=op['alias'])
                z = None
                if op['alias'] is not None:
                    check(set(event) == set(row) | {'operator', 'stage'}, f'alias payload {key}')
                else:
                    end = endpoint(folder, event, key, first[request], final[request])
                    z = np.concatenate((past, end), axis=1)
                    if op['arm'] == 'native':
                        original = natural[request]
                        check(original['past'] == past_pin and original['z'] == digest(z),
                              f'E4.30 natural input {key}')
                        z = None
                jobs.append((row, z, natural[request]))
    check(len(jobs) == 192, 'video census')
    return jobs


def save_video(root, vae, row, packed, original):
    from experiments.E4_30_decode.run import decode, old, store, torch

    start = time.monotonic()
    z = torch.from_numpy(packed.view(np.int16)).view(old.DT)[None].cuda()
    z_pin = old.digest(z)
    check(z_pin == digest(packed), 'VAE input drift')
    y = decode(vae, z)
    prefix = old.digest(y[:, :, :13])
    check(prefix == original['prefix'] and str(y.dtype) == original['dtype'], 'E4.30 prefix or dtype')
    video = (y[:, :, 12:]/2+.5).clamp(0, 1).cpu().float()
    arr = video[0].permute(1, 2, 3, 0).contiguous().numpy()
    name = 'video_'+'_'.join(str(row[k]) for k in FIELDS)+'.npy'
    pin = store(root, name, arr)
    return dict(file=name, file_sha256=pin, rgb=digest(arr), prefix=prefix, past=original['past'],
                z=z_pin, y=old.digest(y), dtype=str(y.dtype), seconds=time.monotonic()-start)


def main(part):
    start = time.monotonic()
    root, decoded = Path(os.environ['E4_OUT']), Path(os.environ['DECODED'])
    check(not any(root.iterdir()), 'nonempty output')
    check((root.parent/'packages').read_bytes() == (decoded.parent/'packages').read_bytes(),
          'E4.30 dependencies')
    natural, _ = load_capture(decoded)
    shards = json.loads(os.environ['E438_SHARDS'])
    jobs = prepare(part, shards, natural)
    count = sum(z is not None for _, z, _ in jobs)
    check(shutil.disk_usage(root).free >= count*82_000_000+1_000_000, 'video space')

    from experiments.E4_30_decode.run import old, torch

    torch.manual_seed(402)
    old.initialize()
    rows = []
    with torch.no_grad():
        vae = old.load_vae()
        check(vae.config.scaling_factor == 1.03682 and vae.config.shift_factor is None
              and not vae.use_temporal_tiling and not vae.use_spatial_tiling, 'native VAE')
        old.log(stage='begin', seed=402, torch=torch.__version__, torch_cuda=torch.version.cuda,
                vae='fp32', autocast='fp16', buffer='bf16', scaling=vae.config.scaling_factor)
        for row, z, original in jobs:
            if z is not None:
                row.update(save_video(root, vae, row, z, original))
            old.log(stage='video', **row)
            rows.append(row)
    files = list(root.glob('*.npy'))
    check(len(files) == count, 'decoded files')
    write(root, 'videos.jsonl', rows)
    seal = dict(videos=digest((root/'videos.jsonl').read_bytes()), rows=len(rows), clips=count,
                part=int(part), routes=os.environ['ROUTES_PIN'], capture=os.environ['CAPTURE_PIN'],
                generations=[pin for _, pin in shards], bytes=sum(f.stat().st_size for f in files),
                allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                seconds=time.monotonic()-start)
    write(root, 'seal.json', seal)
    old.log(stage='end', **seal)


if __name__ == '__main__':
    main(*sys.argv[1:])
