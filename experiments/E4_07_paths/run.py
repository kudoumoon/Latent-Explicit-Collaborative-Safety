"""Intervene only on two rows of paired historical visual keys and values."""
from hashlib import sha256
import gc
import os
from pathlib import Path

import numpy as np
import torch

from experiments.E4_02_history import run as base
from experiments.E4_02_history.analyze import audit_gpu, records
from experiments.E4_01_dit.run import DT, LAYERS, OUT, digest, initialize, load, log, require

SOURCE = Path(os.environ['D'])
DEVICE = torch.device('cuda')
TEXT = ('k_txt', 'v_txt')
VISION = ('k_vision', 'v_vision')
SIDES = ('left', 'right')


def text_hash(kv):
    h = sha256()
    for layer in kv:
        for key in TEXT:
            h.update(bytes.fromhex(digest(layer[key])))
    return h.hexdigest()


def verify(kv, a, b):
    require(len(kv) == len(a) == len(b) == 54, 'depth')
    for out, first, second in zip(kv, a, b):
        for k in VISION:
            t = out[k]
            require(t.shape == (2, 16, 6240, 128) and t.dtype == DT, 'layout')
            for j, source in enumerate((first, second)):
                raw = source[k]
                require(t.stride() == raw.stride() and raw.shape == t.shape and
                        raw.dtype == t.dtype and t.data_ptr() != raw.data_ptr() and
                        torch.equal(t[j].contiguous().view(torch.uint8),
                                    raw[j].contiguous().view(torch.uint8)), 'visual bytes')
        for k in TEXT:
            require(out[k] is first[k] and out[k] is second[k], 'text changed')


def splice(a, b):
    result = []
    for first, second in zip(a, b, strict=True):
        require(set(first) == set(second) == set(VISION + TEXT), 'unexpected cache')
        row = {k: first[k] for k in TEXT}
        for k in VISION:
            x = first[k]
            t = torch.empty_strided(x.size(), x.stride(), device=x.device, dtype=x.dtype)
            t[0].copy_(x[0])
            t[1].copy_(second[k][1])
            row[k] = t
        result.append(row)
    verify(result, a, b)
    return result


def project(x, baseline, donor):
    u = donor.double() - baseline.double()
    v = x.double() - baseline.double()
    norm = torch.linalg.vector_norm
    d = norm(u).item()
    dot = torch.sum(u*v).item()
    p = dot/d**2 if d else None
    e = norm(v-p*u).item()/d if d else None
    return dict(p=p, e=e, dot=dot, donor_diff=d, to_donor_diff=norm(v-u).item())


def layout(net, prompt, seed, writes, references):
    with np.load(SOURCE/f'fixed_{seed}.npz', allow_pickle=False) as fixed:
        image = torch.from_numpy(fixed['image']).cuda()
        vision = torch.from_numpy(fixed['vision']).view(DT).cuda()
    cond = torch.zeros(1, 33, 4, 30, 52, device=DEVICE)
    cond[:, :32, :1] = image
    cond[:, 32, 0] = 1
    cache = base.text_cache(net, *prompt, vision)
    noise = torch.randn((1, 32, 4, 30, 52), device=DEVICE, dtype=DT,
                        generator=torch.Generator(device=DEVICE).manual_seed(seed))
    target = torch.cat([noise, torch.zeros_like(cond)], 1)
    controls = {}
    text = text_hash(cache)
    order = SIDES if seed % 2 else SIDES[::-1]
    mixed = ('WO', 'OW') if seed % 2 else ('OW', 'WO')
    for w in base.WORLDS:
        with np.load(SOURCE/f'input_{seed}_{w}.npz', allow_pickle=False) as data:
            z = torch.from_numpy(data['z']).view(DT).cuda()
        require(all(r[k] is None for r in cache for k in VISION), 'stale history')
        kv, hs, duration = base.forward(net, torch.cat([z, cond], 1), cache, 'write')
        info = dict(noise=digest(noise), kv=base.signature(kv), z=digest(z),
                    hidden=[digest(hs[i]) for i in LAYERS])
        require(all(writes[seed, w][k] == v for k, v in info.items()), 'historical write')
        require(text_hash(kv) == text, 'text write')
        log(stage='write', seed=seed, world=w, seconds=duration, text=text, **info)
        del hs
        if w == 'O':
            empty = kv
        donors = {}
        for cell in (('OO',) if w == 'O' else ('WW', *mixed)):
            a = empty if cell[0] == 'O' else kv
            b = empty if cell[1] == 'O' else kv
            hybrid = splice(a, b)
            for side in order:
                result, seconds = base.query(net, target, hybrid, side)
                verify(hybrid, a, b)
                hashes = {i: digest(t) for i, t in result.items()}
                if cell == 'OO':
                    controls[side] = result
                if cell == 'WW':
                    donors[side] = result
                delta = {i: base.symmetric(t, controls[side][i]) for i, t in result.items()}
                projection = None
                if cell in mixed:
                    projection = {i: project(t, controls[side][i], donors[side][i])
                                  for i, t in result.items()}
                else:
                    require(hashes == references[seed, w, side]['hashes'], 'natural hashes')
                log(stage='query', seed=seed, world=w, cell=cell, side=side,
                    seconds=seconds, hashes=hashes, delta=delta, projection=projection,
                    sources=[writes[seed, 'O' if k == 'O' else w]['kv'] for k in cell])
                del result
            del hybrid, a, b
        if w != 'O':
            require(base.signature(kv) == info['kv'] and text_hash(kv) == text, 'wall mutation')
        del kv, donors
    require(base.signature(empty) == writes[seed, 'O']['kv'] and text_hash(empty) == text,
            'empty mutation')
    log(stage='verified', seed=seed, text=text)


@torch.no_grad()
def main():
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 42*2**30, 'device gate')
    _, references, audit, _ = audit_gpu(SOURCE)
    writes = {(r['seed'], r['world']): r for r in records(SOURCE/'events.jsonl')
              if r.get('stage') == 'write'}
    log(stage='start', seeds=base.SEEDS, layers=LAYERS, cells=["OO","WW","WO","OW"], torch=torch.__version__,
        gpu=torch.cuda.get_device_name(), d01_events=audit['events_sha256'])
    torch.manual_seed(402)
    initialize()
    from hyvideo.pipelines.worldplay_video_pipeline import HunyuanVideo_1_5_Pipeline as Pipe
    from hyvideo.models.transformers.worldplay_1_5_transformer import HunyuanVideo_1_5_DiffusionTransformer
    prompt = base.text(Pipe)
    gc.collect()
    torch.cuda.empty_cache()
    net = load(HunyuanVideo_1_5_DiffusionTransformer, 'transformer/480p_i2v',
               'ar_distilled_action_model/model.safetensors', DT, action=True)
    require(len(net.double_blocks) == 54 and not net.training, 'backbone')
    for seed in base.SEEDS:
        layout(net, prompt, seed, writes, references)
    log(stage='end', allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main()
