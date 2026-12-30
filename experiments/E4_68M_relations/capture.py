"""E4.68-M. Capture a new Diverse batch and retain only F's five training taps.

Arguments are OUT DATA/sensors INDEX_SHA256 E452_PACK START END [ORIGINAL_F_CAPTURE]. The 39 F3
histories already have a capture. Only the four subsequent batches are valid.
"""
import gc
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import torch

from experiments.E4_52_history_binding.protocol import NPW, check, digest, sha, store
from experiments.E4_53_segment.capture import DT, atomic, clock_row, load, telemetry, tensor_sha
from experiments.E4_68F_relations.capture import collect, context, encode, read, restore
from experiments.E4_68F_relations.model import TAPS

BATCH = 39
TOTAL = 195
LAYERS = ('B9', 'B21', 'H')
SLOTS = [frame // 4 for frame in TAPS]
RESERVE = 50 * 2**30


def manifest(root, pin, start, end):
    check(start in range(BATCH, TOTAL, BATCH) and end == start + BATCH, 'new batch only')
    index = root/'index.json'
    check(root.name == 'sensors' and not root.is_symlink()
          and not index.is_symlink() and index.is_file(), 'sensor index')
    data = index.read_bytes()
    check(digest(data) == pin, 'numeric manifest changed')
    entries = json.loads(data)
    check(isinstance(entries, dict) and set(entries) == {f'{i:03d}' for i in range(TOTAL)}
          and all(isinstance(p, str) and re.fullmatch('[0-9a-f]{64}', p) for p in entries.values())
          and data == (json.dumps(entries, sort_keys=True) + '\n').encode(), 'sensor roster')
    return {f'{i:03d}': entries[f'{i:03d}'] for i in range(start, end)}


def compact(state):
    """F.collect already verified all 13 slots, the latent and the native B33 tail."""
    check(set(state) == {*LAYERS, 'Z'} and all(
        state[key].shape == (13, 30, 52, 2048) and state[key].dtype == DT
        and state[key].device.type == 'cpu' for key in LAYERS), 'native HY grid')
    # Advanced indexing allocates compact storage. Saving a view would serialize
    # the complete 13-slot allocation, including the unused observations.
    return {key: state[key][SLOTS] for key in LAYERS}


def ready_memory(required, wait, failed, sample, sleep=time.sleep):
    """Only before loading weights. Do not restart or shorten any capture."""
    check(0 <= wait <= 90 and required > 0, 'preload recheck range')
    for elapsed in range(wait + 1):
        if failed:
            raise failed[0]
        free, total = sample()
        if free >= required:
            return free, total
        print('below admission', elapsed, free, required, flush=True)
        if elapsed < wait:
            sleep(1)
    raise ValueError('admission')


def phase_memory(required, failed, sample, sleep=time.sleep):
    """Wait with the DiT weights still on CPU. Never retry a failed computation."""
    elapsed = 0
    while True:
        if failed:
            raise failed[0]
        free, total = sample()
        check(0 < required <= total, 'invalid phase admission')
        if free >= required:
            print('transition ready', elapsed, free, required, flush=True)
            return free
        if elapsed % 60 == 0:
            print('waiting for DiT', elapsed, free, required, flush=True)
        sleep(1)
        elapsed += 1


@torch.no_grad()
def main(out, root, pin, cache, start, end, failed, reference=None):
    import world_models.hy_worldplay as hy
    base = Path(os.environ['A'])
    check(Path(hy.__file__).resolve() == (base/NPW/'world_models/hy_worldplay.py').resolve(),
          'adapter path')
    jobs = manifest(root, pin, start, end)
    stream = reference is not None
    if stream:
        from . import stream_kv
        check(start>=117, 'only missing batches')
        source0 = json.loads((root/'index.json').read_bytes())['000']
        original = stream_kv.reference(base,reference,source0)
    check(not (out/'done.json').exists() and not any(out.glob('*.partial'))
          and not any(out.glob('*.pt')) and not any(out.glob('[0-9][0-9][0-9].json')),
          'output exists')
    # Each three-layer BF16 payload is 95,846,400 bytes before serialization.
    check(shutil.disk_usage(out).free > RESERVE + len(jobs)*92*2**20, 'disk reserve')
    torch.manual_seed(453)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(torch.cuda.device_count() == 1, 'device binding')
    device = torch.device('cuda')
    cap, required = (int(os.environ[k])*2**20 for k in ('CAP_MIB', 'START_MIB'))
    wait = int(os.environ.get('E468M_WAIT_FOR_FREE_SECONDS', '0'))
    free, total = ready_memory(required, wait, failed, torch.cuda.mem_get_info)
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
    sequence = {'000':source0,**jobs} if stream else jobs
    for i, source in sequence.items():
        if failed:
            raise failed[0]
        sensor = root/(i+'.npz')
        check(not sensor.is_symlink() and sensor.is_file(), 'sensor file')
        frames, path, k = read(sensor, source)
        stage[i] = encode(hy, vae, vision, frames, device), path, k
        print('vision', i, clock_row(t0), flush=True)
        del frames
    vae.cpu()
    vision.cpu()
    del vae, vision
    gc.collect()
    torch.cuda.empty_cache()
    phase_memory(cap, failed, torch.cuda.mem_get_info)
    dit.to(device)
    records = {}
    size = 0
    for i, source in sequence.items():
        if failed:
            raise failed[0]
        check(shutil.disk_usage(out).free > RESERVE, 'disk reserve')
        bundle, path, k = stage.pop(i)
        visual = restore(bundle, device)
        args = (hy, dit, text, visual, path, k, device, points)
        pilot = i == f'{start:03d}'
        if stream:
            def write_only():
                return stream_kv.inspect_write(dit.double_blocks,lambda:context(*args))
            state = collect(dit,write_only,bundle[0][0],pilot)
            if i=='000':
                gate = stream_kv.certify(state,reference,original,bundle[1],k)
                store(out/'equivalence.json',gate)
                print('equal F3 000',clock_row(t0),flush=True)
                del bundle,visual,args,state
                continue
        else:
            state = collect(dit, lambda: context(*args), bundle[0][0], pilot)
        tail = tensor_sha(state['H'][-4:])
        taps = compact(state)
        del visual, args, state
        dest = out/(i+'.pt')
        atomic(dest, taps)
        size += dest.stat().st_size
        meta = out/(i+'.json')
        store(meta, dict(index=i, source=source, slots=len(TAPS), frame_ids=TAPS,
                         source_slots=13, model_k=k.tolist(), visual=bundle[1],
                         native_repeat=pilot and not stream, tail=tail, sha=sha(dest),
                         **(dict(stream_repeat=pilot) if stream else {}),
                         bytes=dest.stat().st_size, **clock_row(t0)))
        records[i] = sha(meta)
        print('sealed', i, len(records), size, clock_row(t0), flush=True)
        del bundle, taps
    check(not stage and records.keys() == jobs.keys(), 'incomplete records')
    return dict(input=pin, start=start, end=end, records=records, bytes=size,
                **(dict(equivalence=sha(out/'equivalence.json')) if stream else {}))


if __name__ == '__main__':
    folder, source, pin, cache, start, end, *extra = sys.argv[1:]
    check(len(extra)<=1,'optional reference folder')
    out, root = Path(folder), Path(source)
    check(not out.resolve().is_relative_to(root.resolve()), 'separate capture directory')
    os.umask(0o077)
    with telemetry(out) as failure:
        seal = main(out, root, pin, Path(cache), int(start), int(end), failure, Path(extra[0]) if extra else None)
    store(out/'done.json', seal)
