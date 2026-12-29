"""One immutable two-layout panel. Condition on observations, never on evaluation images."""
import gc
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from experiments.E4_01_dit.run import DT, LAYERS, OUT, digest, initialize, log, require
from experiments.E4_15_revisit import run as old
from experiments.E4_18_denoise import protocol, run as replay
from experiments.E4_27_binding.worker import staged_text, streamed_load
from experiments.E4_29_increment.run import LEDGERS, SHAPE, read, table, write, digest as checksum
from wms.history_mix import intervene
from .routes import SEEDS, cases, plans, read_requests


def earlier():
    raw = (Path('E4 v1')/protocol.SOURCE).read_bytes()
    writes, queries = protocol.index(protocol.pin(raw))
    encoded = []
    for line in raw.splitlines():
        row = json.loads(line)
        if row.get('stage') == 'end':
            break
        if row.get('stage') == 'encode':
            encoded.append(row)
    enc = table(encoded, 'encode', 'seed world')
    require(len(enc) == 48, 'history ledger')
    return writes, queries, enc


def native_identity(key, trace, saved):
    # Read the immutable comparator only after saving the natural replay.
    raw = (Path('E4 v1/outputs')/LEDGERS[1][0]/'events.jsonl').read_bytes()
    require(checksum(raw) == LEDGERS[1][1], 'E4.18 ledger')
    for line in raw.splitlines():
        item = json.loads(line)
        if item.get('stage') == 'end':
            break
        if (item.get('stage') == 'query' and item['arm'] == 'final' and
                tuple(item[k] for k in ('seed', 'world', 'side', 'n')) == key):
            require(item['trace'] == trace and item['saved']['final'] == saved, 'E4.18 replay')
            return
    raise ValueError('missing original endpoint')


def observations(pipe, seeds, features, enc):
    from hyvideo.utils.data_utils import resize_and_center_crop
    encoder = pipe._load_vision_encoder(str(old.base.RUNTIME), old.DEVICE)
    states = {}
    for s in seeds:
        rgb, info = old.read(old.PANEL/'past'/f'{s}_O.npz', 13)
        require(all(enc[s, 'O'][k] == v for k, v in info.items()), 'common history')
        image = resize_and_center_crop(rgb[0], target_width=832, target_height=480)
        vision = encoder.encode_images(image).last_hidden_state.to(DT).cpu()
        current = read(features/f'current_{s}.npy', (32, 30, 52), np.float32)
        first = torch.from_numpy(current).half()[None, :, None]
        require(np.array_equal(first[0, :, 0].float().numpy(), current), 'current precision')
        for u, w, _ in cases([s]):
            row = enc[u, w]
            require(row['first'] == row['last'] == info['first'] and row['vision'] == digest(vision)
                    and row['initial'] == digest(first), 'unpinned observation')
        states[s] = first, vision
    return states


def buffer(path, identity):
    array = read(path, SHAPE, np.uint16)
    require(checksum(array) == identity, 'BF16 input mismatch')
    return torch.from_numpy(array.view(np.int16)).view(DT)[None].cuda()


def first_step(net, kv, side, x, schedule, ref, op, native):
    from hyvideo.models.transformers import worldplay_1_5_transformer as model
    require(x.dtype == DT and tuple(x.shape) == (1, *SHAPE)
            and digest(x) == ref['noise'], 'native initial noise')
    t = schedule.timesteps[0]
    require(t.item() == 1000., 'first time')
    before = digest(x)
    pad = torch.zeros(1, 33, 4, 30, 52, device=old.DEVICE, dtype=torch.float32)
    target = torch.cat([x, pad], 1)
    require(digest(target) == ref['input'] and schedule.scale_model_input(target, t) is target,
            'unverified first input')
    with intervene(model, op['pairs'], op['mode'], zero=native) as audit:
        result, _, view, action = old.probe(net, target, kv, side)
    require(view == ref['view_x'] and action == ref['code'] and digest(target) == ref['input'],
            'camera or input drift')
    hashes = {k: digest(v) for k, v in result.items()}
    require(set(hashes) == set(ref['hashes']) and all(hashes[k] == ref['hashes'][k]
            for k in ('0', '13')), 'pre-intervention activation')
    if native:
        require(hashes == ref['hashes'], 'native first-step drift')
    v = result['output']
    y = schedule.step(v, t, x, return_dict=False)[0]
    require(y.dtype == torch.float32 and schedule.step_index == 1 and digest(x) == before,
            'first integration')
    after = y.to(DT)
    trace = dict(i=0, t=t.item(), input=ref['input'], before=before, velocity=hashes['output'],
                 velocity_dtype=str(v.dtype), integrated=digest(y), after=digest(after))
    return after, trace, hashes, audit[0]


def context(net, prompt, state, features, key, ref):
    s, world, _ = key
    first, vision = state
    condition = torch.zeros(1, 33, 4, 30, 52, device=old.DEVICE)
    condition[:, :32, :1] = first.cuda()
    condition[:, 32, 0] = 1
    cache = old.base.text_cache(net, *prompt, vision.cuda())
    z = buffer(features/f'vae_{s}_{world}.npy', ref['z'])
    x = torch.cat([z, condition], 1)
    require(digest(x) == ref['input'] and old.text_hash(cache) == ref['text'], 'write input')
    kv, hidden, elapsed = old.base.forward(net, x, cache, 'write')
    require(digest(x) == ref['input'] and old.base.signature(kv) == ref['kv']
            and [digest(hidden[i]) for i in LAYERS] == ref['hidden']
            and old.text_hash(kv) == old.text_hash(cache) == ref['text']
            and all(r[k] is None for r in cache for k in old.VISION), 'write drift')
    log(stage='write', **ref, seconds=elapsed)
    return kv, [t.clone() for t in old.visual(kv)]


def immutable(kv, snapshot, ref):
    require(old.text_hash(kv) == ref['text'] and all(torch.equal(a, b)
            for a, b in zip(snapshot, old.visual(kv), strict=True)), 'modified KV')


def endpoint(key, arm, tensor):
    name = 'final_'+'_'.join(map(str, (*key, arm)))+'.npy'
    temp = OUT/(name+'.partial')
    saved = old.save(temp, tensor[0])
    require(not (OUT/name).exists(), 'endpoint already exists')
    temp.rename(OUT/name)
    return name, saved


def generate(net, prompt, states, key, requests, features, writes, queries, results, repeat=False):
    s, world, side = key
    ref = writes[s, world]
    kv, snapshot = context(net, prompt, states[s], features, key, ref)
    ops = {op['arm']: op for op in plans(requests[key])}
    require(not repeat or ops['indexed']['alias'] is None, 'repeat needs positive treatment')
    for n in ((0,) if repeat else (0, 1)):
        full = (*key, n)
        pin = queries[full]
        require(pin['text'] == ref['text'] and pin['kv'] == ref['kv']
                and pin['noise_seed'] == s+100000*n, 'query identity')
        noise = buffer(features/f'noise_{s}_{n}.npy', pin['noise'])
        done = set()
        for arm in (('indexed',) if repeat else ops):
            op = ops[arm]
            row = dict(stage='generation', seed=s, world=world, side=side, n=n, arm=arm,
                       alias=op['alias'], operator=op['operator'])
            if op['alias'] is not None:
                require(op['alias'] in done, 'alias order')
            else:
                start = old.base.clock()
                schedule = replay.sampler()
                native = arm == 'native'
                apply = ops['indexed'] if native else op
                x, info, hashes, measure = first_step(net, kv, side, noise.clone(), schedule, pin,
                                                       apply, native)
                if repeat:
                    prior, = [r for r in results if (r['seed'], r['world'], r['side'], r['n'],
                              r['arm']) == (*full, arm)]
                    require(info == prior['trace'][0] and hashes == prior['hashes']
                            and measure == prior['attention'], 'reverse replay mismatch')
                    immutable(kv, snapshot, pin)
                    log(stage='reverse', seed=s, world=world, side=side, n=n, arm=arm, hashes=hashes,
                        trace=info, operator=op['operator'], seconds=old.base.clock()-start)
                    continue
                trace = [info]
                for i in (1, 2, 3):
                    x, _, info = replay.step(net, kv, side, x, schedule, i, pin)
                    trace.append(info)
                immutable(kv, snapshot, pin)
                require(digest(noise) == pin['noise'], 'noise mutation')
                name, saved = endpoint(full, arm, x)
                require(saved['native'] == trace[-1]['after'], 'endpoint orientation')
                if native:
                    native_identity(full, trace, saved)
                row.update(file=name, saved={'final': saved}, trace=trace, hashes=hashes,
                           attention=measure, seconds=old.base.clock()-start)
                done.add(arm)
            log(**row)
            results.append(row)


@torch.no_grad()
def main(shard):
    require(shard in list('012345') and not any(OUT.iterdir()) and
            shutil.disk_usage(OUT).free >= 45*2**30, 'existing outputs or disk')
    require(torch.cuda.device_count() == 1, 'GPU isolation')
    torch.manual_seed(402)
    torch.backends.cuda.matmul.allow_tf32 = False
    initialize()
    start = old.base.clock()
    seeds = SEEDS[2*int(shard):2*int(shard)+2]
    features = Path(os.environ['FEATURES'])
    requests = read_requests()
    first, queries, enc = earlier()
    from hyvideo.pipelines.worldplay_video_pipeline import HunyuanVideo_1_5_Pipeline as Pipe
    from hyvideo.models.transformers.worldplay_1_5_transformer import HunyuanVideo_1_5_DiffusionTransformer
    log(stage='start', shard=int(shard), seeds=seeds, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), mode='original BF16 blocks, streamed', text=old.base.PROMPT,
        seed=402, layers=LAYERS, routes=os.environ['ROUTES_PIN'], ledgers=LEDGERS)
    prompt = staged_text(Pipe, old.base.text)
    prompt_hash = [digest(x) for x in prompt]
    gc.collect()
    torch.cuda.empty_cache()
    states = observations(Pipe, seeds, features, enc)
    gc.collect()
    torch.cuda.empty_cache()
    net = streamed_load(HunyuanVideo_1_5_DiffusionTransformer, 'transformer/480p_i2v',
                        'ar_distilled_action_model/model.safetensors', DT, action=True)
    results = []
    for s in seeds:
        for key in cases([s]):
            generate(net, prompt, states, key, requests, features, first, queries, results)
        if s == SEEDS[0]:
            for key in reversed(list(cases([s]))):
                generate(net, prompt, states, key, requests, features, first, queries, results, True)
        log(stage='checkpoint', seed=s, n=len(results), seconds=old.base.clock()-start)
    require(len(results) == 64 and [digest(x) for x in prompt] == prompt_hash, 'census or prompt')
    write(OUT, 'generations.jsonl', results)
    seal = dict(generations=checksum((OUT/'generations.jsonl').read_bytes()), shard=int(shard),
                routes=os.environ['ROUTES_PIN'], rows=len(results), prompt_hash=prompt_hash,
                endpoints=sum(r['alias'] is None for r in results), seconds=old.base.clock()-start,
                allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    write(OUT, 'seal.json', seal)
    log(stage='end', **seal)


if __name__ == '__main__':
    main(*sys.argv[1:])
