"""Factorial intervention on the discrete action input to the frozen D01 query."""
import gc
import os
from pathlib import Path

import numpy as np
import torch

from experiments.E4_02_history import run as base
from experiments.E4_02_history.analyze import audit_gpu, records
from experiments.E4_01_dit.run import DT, LAYERS, digest, initialize, load, log, require

SOURCE = Path(os.environ['D'])
DEVICE = torch.device('cuda')
DIRS = {'L': 'left', 'R': 'right'}
PAIRS = ('LL', 'LR', 'RL', 'RR')


def intervene(net, target, kv, pair):
    """Check the original kwargs and replace only the discrete action argument."""
    pose, action = (DIRS[key] for key in pair)
    original_view, original_code = base.cameras(pose)
    _, new_code = base.cameras(action)
    visits = []

    def replace_code(module, args, kwargs):
        require(not visits and not kwargs['cache_vision'], 'unexpected hook')
        require(torch.equal(kwargs['viewmats'], original_view), 'unexpected view')
        require(torch.equal(kwargs['action'], original_code), 'unexpected action')
        visits.append(pair)
        if action != pose:
            return args, dict(kwargs, action=new_code)
        return None

    with net.register_forward_pre_hook(replace_code, with_kwargs=True):
        out, elapsed = base.query(net, target, kv, pose)
    require(visits == [pair], 'missing intervention')
    return out, elapsed


def visual(kv):
    for block in kv:
        for k in ('k_vision', 'v_vision'):
            tensor = block[k]
            require(tensor.shape == (2, 16, 6240, 128) and tensor.dtype == DT, 'visual format')
            yield tensor.contiguous().view(torch.uint8)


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
    for w in base.WORLDS:
        with np.load(SOURCE/f'input_{seed}_{w}.npz', allow_pickle=False) as data:
            z = torch.from_numpy(data['z']).view(DT).cuda()
        require(all(r[k] is None for r in cache for k in ('k_vision', 'v_vision')), 'stale history')
        kv, hs, duration = base.forward(net, torch.cat([z, cond], 1), cache, 'write')
        info = dict(noise=digest(noise), kv=base.signature(kv), z=digest(z),
                    hidden=[digest(hs[i]) for i in LAYERS])
        require(all(writes[seed, w][k] == v for k, v in info.items()), f'write difference {seed} {w}')
        clone = [t.clone() for t in visual(kv)]
        require(len(clone) == 108, 'incomplete visual cache')
        log(stage='write', seed=seed, world=w, seconds=duration,
            visual_bytes=sum(t.numel() for t in clone), **info)
        for pair in (PAIRS if seed % 2 else PAIRS[::-1]):
            result, elapsed = intervene(net, target, kv, pair)
            require(len(kv) == 54 and all(torch.equal(x, y) for x, y in zip(clone, visual(kv))),
                    'mutated visual cache')
            hashes = {i: digest(t) for i, t in result.items()}
            if pair[0] == pair[1]:
                ref = references[seed, w, DIRS[pair[0]]]
                require(hashes == ref['hashes'], f'natural query mismatch {seed} {w} {pair}')
            if w == 'O':
                controls[pair] = result
            delta = {i: base.symmetric(t, controls[pair][i]) for i, t in result.items()}
            log(stage='query', seed=seed, world=w, pair=pair, seconds=elapsed,
                hashes=hashes, delta=delta, kv=info['kv'])
        del clone, hs, kv


@torch.no_grad()
def main():
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 42*2**30, 'device gate')
    _, references, audit, _ = audit_gpu(SOURCE)
    writes = {(r['seed'], r['world']): r for r in records(SOURCE/'events.jsonl')
              if r.get('stage') == 'write'}
    log(stage='start', seeds=base.SEEDS, layers=LAYERS, pairs=PAIRS, torch=torch.__version__,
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
