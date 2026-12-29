"""Joint branch, time, key and value interventions on frozen HY history."""
import gc
from pathlib import Path

import numpy as np
import torch

from experiments.E4_01_dit.run import DT, LAYERS, digest, initialize, load, log, require
from experiments.E4_02_history import run as base
from experiments.E4_02_history.analyze import audit_gpu, records
from experiments.E4_02_movement.run import PAIRS, intervene
from experiments.E4_07_paths.run import TEXT, VISION, text_hash
from experiments.E4_10_temporal.run import SOURCE, DEVICE, read_z, first_segments, combine
from experiments.E4_22_keys.protocol import MOV, TEMP, action_pairs, segments


def check_cache(out, donor, empty, cell):
    require(len(out) == len(donor) == len(empty) == 54, 'depth')
    for row, a, b in zip(out, donor, empty, strict=True):
        require(all(row[k] is a[k] and row[k] is b[k] for k in TEXT), 'text')
        for key in VISION:
            t = row[key]
            require(t.shape == (2, 16, 6240, 128) and t.dtype == DT, 'layout')
            for j, s, take in segments(cell, key):
                src = (a if take else b)[key]
                require(src.dtype == DT and src.shape == t.shape and t.stride() == src.stride()
                        and t.data_ptr() != src.data_ptr()
                        and torch.equal(t[j, :, s].contiguous().view(torch.uint8),
                                        src[j, :, s].contiguous().view(torch.uint8)), 'source')


def splice(donor, empty, cell):
    out = []
    for a, b in zip(donor, empty, strict=True):
        require(set(a) == set(b) == set(TEXT+VISION), 'cache keys')
        row = {k: a[k] for k in TEXT}
        for key in VISION:
            raw = b[key]
            t = torch.empty_strided(raw.size(), raw.stride(), device=raw.device, dtype=raw.dtype)
            for j, s, take in segments(cell, key):
                t[j, :, s].copy_((a if take else b)[key][j, :, s])
            row[key] = t
        out.append(row)
    check_cache(out, donor, empty, cell)
    return out


def interactions(seed, wall, cell, controls, natural, probes):
    for pose in 'LR':
        plus, minus = action_pairs(wall, pose)
        for layer in controls[plus]:
            def switch(group):
                return ((group[plus][layer].double() - controls[plus][layer].double())
                        - (group[minus][layer].double() - controls[minus][layer].double()))
            u, v = switch(natural), switch(probes)
            norm = torch.linalg.vector_norm
            d = norm(u).item()
            dot = torch.sum(u*v).item()
            p = dot/d**2 if d else None
            log(stage='interaction', seed=seed, world=wall, cell=cell, pose=pose, layer=layer,
                ref=d, length=norm(v).item(), dot=dot, p=p,
                e=norm(v-p*u).item()/d if d else None)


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
    text = text_hash(cache)
    z0 = read_z(seed, 'O')
    controls = {}
    for w in base.WORLDS:
        wall = read_z(seed, w)
        natural = {}
        for kind in (('O',) if w == 'O' else ('W', 'Z')):
            z = wall if kind != 'Z' else combine(torch.empty_like(wall), wall, z0,
                                                 (slice(0, 3), slice(3, 4)))
            require(all(r[k] is None for r in cache for k in VISION), 'stale history')
            kv, hs, duration = base.forward(net, torch.cat([z, cond], 1), cache, 'write')
            info = dict(noise=digest(noise), kv=base.signature(kv), z=digest(z),
                        hidden=[digest(hs[i]) for i in LAYERS], text=text_hash(kv),
                        segments=first_segments(kv), slices=[digest(z[:, :, j]) for j in range(4)])
            del hs
            ref = writes[seed, w, kind]
            require(all(ref[k] == v for k, v in info.items()) and info['text'] == text, 'write')
            log(stage='write', seed=seed, world=w, kind=kind, seconds=duration, **info)
            if kind == 'O':
                empty = kv
            mixed = ('J', 'K', 'V')
            cells = (mixed if seed % 2 else mixed[::-1]) if kind == 'Z' else (kind,)
            for cell in cells:
                hybrid = splice(kv, empty, cell)
                probes = {}
                for pair in (PAIRS if seed % 2 else PAIRS[::-1]):
                    result, seconds = intervene(net, target, hybrid, pair)
                    check_cache(hybrid, kv, empty, cell)
                    hashes = {i: digest(t) for i, t in result.items()}
                    if cell in ('O', 'W'):
                        require(hashes == references[seed, w, pair]['hashes'], 'D03 mismatch')
                    if cell == 'O':
                        controls[pair] = result
                    if cell == 'W':
                        natural[pair] = result
                    probes[pair] = result
                    delta = {i: base.symmetric(t, controls[pair][i]) for i, t in result.items()}
                    log(stage='query', seed=seed, world=w, cell=cell, pair=pair,
                        seconds=seconds, hashes=hashes, delta=delta)
                    del result
                del hybrid
                if cell != 'O':
                    interactions(seed, w, cell, controls, natural, probes)
                del probes
            if kind != 'O':
                require(base.signature(kv) == info['kv'] and text_hash(kv) == text, 'source mutation')
            del kv
    require(base.signature(empty) == writes[seed, 'O', 'O']['kv'] and text_hash(empty) == text,
            'empty mutation')
    log(stage='verified', seed=seed, text=text)


@torch.no_grad()
def main():
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 43*2**30, 'device gate')
    _, _, audit, _ = audit_gpu(SOURCE)
    writes = {(r['seed'], r['world'], r['kind']): r for r in records(Path(TEMP)/'events.jsonl')
              if r.get('stage') == 'write'}
    references = {(r['seed'], r['world'], r['pair']): r for r in records(Path(MOV)/'events.jsonl')
                  if r.get('stage') == 'query'}
    require(len(writes) == 60 and len(references) == 144, 'reference count')
    log(stage='start', seeds=base.SEEDS, layers=LAYERS, torch=torch.__version__,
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
    patch = net.img_in.proj
    require(net.img_in.flatten and tuple(net.patch_size) == (1, 1, 1)
            and tuple(patch.kernel_size) == tuple(patch.stride) == (1, 1, 1)
            and tuple(patch.padding) == (0, 0, 0)
            and tuple(patch.weight.shape) == (2048, 65, 1, 1, 1), 'time order')
    log(stage='patch', kernel=patch.kernel_size, stride=patch.stride, weight=list(patch.weight.shape))
    for seed in base.SEEDS:
        layout(net, prompt, seed, writes, references)
    log(stage='end', allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main()
