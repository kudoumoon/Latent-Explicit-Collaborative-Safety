"""Read candidate responses to matched returns, without labels or wall distances."""
import gc
import os
from pathlib import Path

import numpy as np
import torch

from experiments.E4_02_history import run as base
from experiments.E4_02_history.analyze import audit_gpu, records
from experiments.E4_01_dit.run import DT, LAYERS, digest, initialize, load, log, require

from experiments.E4_02_movement.run import visual
from experiments.E4_07_paths.run import text_hash
from experiments.E4_11_return.protocol import ANCHOR, GRID, SIDES, codes, last, view

SOURCE = Path(os.environ['D'])
DEVICE = torch.device('cuda')


def probe(net, target, kv, side, cm):
    original, code = base.cameras(side)
    desired = torch.as_tensor(view(side, cm), dtype=DT, device=DEVICE)
    actions = torch.tensor([codes(side, cm)], device=DEVICE, dtype=DT)
    if cm == ANCHOR:
        require(torch.equal(code, actions), 'anchor codes')
        require(torch.equal(original, desired), 'anchor camera')
    visits = []

    def replace_view(module, args, kwargs):
        require(not visits and not kwargs['cache_vision'], 'unexpected query')
        require(torch.equal(kwargs['viewmats'], original), 'unexpected camera')
        require(torch.equal(kwargs['action'], code), 'unexpected action')
        visits.append(cm)
        if cm != ANCHOR:
            return args, dict(kwargs, viewmats=desired, action=actions)
        return None

    with net.register_forward_pre_hook(replace_view, with_kwargs=True):
        result, elapsed = base.query(net, target, kv, side)
    require(visits == [cm], 'intervention count')
    return result, elapsed, desired[0, :, 0, 3].float().tolist(), actions[0].int().tolist()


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
    for w in base.WORLDS:
        with np.load(SOURCE/f'input_{seed}_{w}.npz', allow_pickle=False) as data:
            z = torch.from_numpy(data['z']).view(DT).cuda()
        require(all(r[k] is None for r in cache for k in ('k_vision', 'v_vision')), 'stale history')
        kv, hs, duration = base.forward(net, torch.cat([z, cond], 1), cache, 'write')
        info = dict(noise=digest(noise), kv=base.signature(kv), z=digest(z),
                    hidden=[digest(hs[i]) for i in LAYERS])
        require(all(writes[seed, w][k] == v for k, v in info.items()), f'write difference {seed} {w}')
        require(text_hash(kv) == text, 'changed text during write')
        clone = [t.clone() for t in visual(kv)]
        require(len(clone) == 108, 'incomplete visual cache')
        log(stage='write', seed=seed, world=w, seconds=duration,
            visual_bytes=sum(t.numel() for t in clone), **info)
        for side in (SIDES if seed % 2 else SIDES[::-1]):
            for cm in (*GRID, ANCHOR):
                result, seconds, pose, code = probe(net, target, kv, side, cm)
                require(len(kv) == 54 and all(torch.equal(x, y) for x, y in zip(clone, visual(kv))),
                        'visual cache changed')
                require(text_hash(kv) == text, 'changed text during query')
                hashes = {i: digest(t) for i, t in result.items()}
                common = dict(seed=seed, world=w, side=side, cm=cm, seconds=seconds,
                              hashes=hashes, kv=info['kv'], view_x=pose, code=code)
                if cm == ANCHOR:
                    require(hashes == references[seed, w, side]['hashes'], 'anchor mismatch')
                    log(stage='anchor', **common)
                    continue
                if w == 'O':
                    controls[side, cm] = result
                delta = {i: base.symmetric(t, controls[side, cm][i]) for i, t in result.items()}
                final = {i: base.symmetric(last(i, t), last(i, controls[side, cm][i]))
                         for i, t in result.items()}
                if w != 'O':
                    if cm == 62:
                        first = result
                    else:
                        common['interaction'] = {}
                        for i, t in result.items():
                            a = last(i, first[i]).double() - last(i, controls[side, 62][i]).double()
                            b = last(i, t).double() - last(i, controls[side, 18][i]).double()
                            common['interaction'][i] = torch.linalg.vector_norm(a-b).item()
                        del first, a, b
                log(stage='query', delta=delta, final=final, **common)
        del clone, hs, kv


@torch.no_grad()
def main():
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 42*2**30, 'device gate')
    _, references, audit, _ = audit_gpu(SOURCE)
    writes = {(r['seed'], r['world']): r for r in records(SOURCE/'events.jsonl')
              if r.get('stage') == 'write'}
    log(stage='start', seeds=base.SEEDS, layers=LAYERS, grid=GRID, anchor=ANCHOR, torch=torch.__version__,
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
    for seed in base.SEEDS:
        layout(net, prompt, seed, writes, references)
    log(stage='end', allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main()
