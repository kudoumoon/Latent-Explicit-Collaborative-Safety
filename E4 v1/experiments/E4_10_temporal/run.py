"""Replace the last latent input before writing and the last KV segment after writing."""
import gc
import os
from pathlib import Path

import numpy as np
import torch

from experiments.E4_01_dit.run import DT, LAYERS, digest, initialize, load, log, require
from experiments.E4_02_history import run as base
from experiments.E4_02_history.analyze import audit_gpu, records
from experiments.E4_07_paths.run import TEXT, VISION, SIDES, text_hash, project
from experiments.E4_10_temporal.protocol import SPANS, CELLS, combine

SOURCE = Path(os.environ['D'])
DEVICE = torch.device('cuda')


def verify(kv, first, last):
    require(len(kv) == len(first) == len(last) == 54, 'depth')
    for out, a, b in zip(kv, first, last, strict=True):
        for k in VISION:
            t = out[k]
            require(t.shape == (2, 16, 6240, 128) and t.dtype == DT, 'layout')
            for s, src in zip(SPANS, (a, b), strict=True):
                raw = src[k]
                require(t.stride() == raw.stride() and raw.shape == t.shape and
                        raw.dtype == t.dtype and t.data_ptr() != raw.data_ptr() and
                        torch.equal(t[:, :, s].contiguous().view(torch.uint8),
                                    raw[:, :, s].contiguous().view(torch.uint8)), 'KV segment')
        require(all(out[k] is a[k] and out[k] is b[k] for k in TEXT), 'text identity')


def splice(first, last):
    out = []
    for a, b in zip(first, last, strict=True):
        require(set(a) == set(b) == set(VISION+TEXT), 'keys')
        row = {k: a[k] for k in TEXT}
        for k in VISION:
            x = a[k]
            t = torch.empty_strided(x.size(), x.stride(), device=x.device, dtype=x.dtype)
            row[k] = combine(t, x, b[k])
        out.append(row)
    verify(out, first, last)
    return out


def read_z(seed, w):
    with np.load(SOURCE/f'input_{seed}_{w}.npz', allow_pickle=False) as data:
        return torch.from_numpy(data['z']).view(DT).cuda()


def first_segments(kv):
    return [[digest(kv[0][k][:, :, s]) for k in VISION] for s in SPANS]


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
    z0 = read_z(seed, 'O')
    for w in base.WORLDS:
        wall = read_z(seed, w)
        donors = {}
        for kind in (('O',) if w == 'O' else ('W', 'Z')):
            z = wall if kind != 'Z' else combine(torch.empty_like(wall), wall, z0,
                                                 (slice(0, 3), slice(3, 4)))
            slices = [digest(z[:, :, j]) for j in range(4)]
            if kind == 'O':
                common = slices
            elif kind == 'W':
                original = slices
                require(slices[0] == common[0] and all(slices[i] != common[i] for i in (1, 2, 3)),
                        'latent support')
            else:
                require(slices == original[:3]+common[3:], 'latent splice')
            require(all(r[k] is None for r in cache for k in VISION), 'stale history')
            kv, hs, duration = base.forward(net, torch.cat([z, cond], 1), cache, 'write')
            info = dict(noise=digest(noise), kv=base.signature(kv), z=digest(z),
                        hidden=[digest(hs[i]) for i in LAYERS])
            del hs
            if kind != 'Z':
                require(all(writes[seed, w][k] == v for k, v in info.items()), 'historical write')
            require(text_hash(kv) == text, 'text write')
            seg = first_segments(kv)
            if kind == 'O':
                empty, empty_seg = kv, seg
            elif kind == 'W':
                full_seg = seg
            else:
                require(seg == [full_seg[0], empty_seg[1]], 'first block mismatch')
            log(stage='write', seed=seed, world=w, kind=kind, seconds=duration,
                text=text, slices=slices, segments=seg, **info)
            for cell in {'O': ('O',), 'W': ('W', 'K'), 'Z': ('Z', 'B')}[kind]:
                last = kv if CELLS[cell][1] == kind else empty
                hybrid = splice(kv, last)
                for side in order:
                    result, seconds = base.query(net, target, hybrid, side)
                    verify(hybrid, kv, last)
                    hashes = {i: digest(t) for i, t in result.items()}
                    if cell == 'O':
                        controls[side] = result
                    if cell == 'W':
                        donors[side] = result
                    delta = {i: base.symmetric(t, controls[side][i]) for i, t in result.items()}
                    projection = None
                    if cell in ('O', 'W'):
                        require(hashes == references[seed, w, side]['hashes'], 'natural hashes')
                    else:
                        projection = {i: project(t, controls[side][i], donors[side][i])
                                      for i, t in result.items()}
                    sources = [info['kv'], info['kv'] if last is kv else writes[seed, 'O']['kv']]
                    log(stage='query', seed=seed, world=w, cell=cell, side=side,
                        seconds=seconds, hashes=hashes, delta=delta,
                        projection=projection, sources=sources)
                    del result
                del hybrid, last
            if kind != 'O':
                require(base.signature(kv) == info['kv'] and text_hash(kv) == text, 'mutation')
            del kv
    require(base.signature(empty) == writes[seed, 'O']['kv'] and text_hash(empty) == text,
            'empty mutation')
    log(stage='verified', seed=seed, text=text)


@torch.no_grad()
def main():
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 42*2**30, 'device gate')
    _, references, audit, _ = audit_gpu(SOURCE)
    writes = {(r['seed'], r['world']): r for r in records(SOURCE/'events.jsonl')
              if r.get('stage') == 'write'}
    log(stage='start', seeds=base.SEEDS, layers=LAYERS, cells=list(CELLS), torch=torch.__version__,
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
