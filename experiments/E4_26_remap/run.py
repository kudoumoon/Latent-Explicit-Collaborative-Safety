"""E4.26 native HY. No label-conditioned control, fitted probe or future image."""
import gc
from hashlib import sha256
import json

import numpy as np
import torch

from experiments.E4_01_dit.run import DT, OUT, LAYERS, initialize, load, require, log, digest
from experiments.E4_02_history import run as base
from experiments.E4_26_remap.scene import SEEDS, CELLS, SIGNS, panel, camera, summary

DEVICE = base.DEVICE


VISION = ('k_vision', 'v_vision')


def text_hash(kv):
    h = sha256()
    require(len(kv) == 54, 'text depth')
    for layer in kv:
        for name in ('k_txt', 'v_txt'):
            h.update(bytes.fromhex(digest(layer[name])))
    return h.hexdigest()


def visual(kv):
    require(len(kv) == 54, 'visual depth')
    for layer in kv:
        for name in VISION:
            x = layer[name]
            require(x.shape == (2, 16, 6240, 128) and x.dtype == DT, 'visual cache')
            yield x.contiguous().view(torch.uint8)


def preflight():
    refs = {}
    with (OUT/'geometry.jsonl').open('x') as f:
        for seed in SEEDS:
            videos, rows = panel(seed)
            refs[seed] = {a: summary(rgb) for a, rgb in videos.items()}
            for row in rows:
                print(json.dumps(dict(row, rgb=refs[seed][row['s']*row['a']]), allow_nan=False), file=f)
    return refs


def histories(pipe, refs):
    from hyvideo.utils.data_utils import generate_crop_size_list, get_closest_ratio, resize_and_center_crop
    from hyvideo.models.autoencoders.hunyuanvideo_15_vae_w_cache import AutoencoderKLConv3D
    encoder = pipe._load_vision_encoder(str(base.RUNTIME), DEVICE)
    buckets = generate_crop_size_list(640, 16)
    dims, _ = get_closest_ratio(480, 832, np.array([round(h/w, 5) for h, w in buckets]), buckets)
    require(tuple(dims) == (480, 832), 'bucket')
    vae = load(AutoencoderKLConv3D, 'vae', 'runtime/vae/diffusion_pytorch_model.safetensors',
               torch.float32)

    def encode(frames):
        with torch.autocast('cuda', dtype=torch.float16):
            z = vae.encode(frames[None].transpose(1, 2).contiguous()).latent_dist.mode()
            z.mul_(vae.config.scaling_factor)
        require(z.shape == (1, 32, 1+(len(frames)-1)//4, 30, 52)
                and torch.isfinite(z).all().item(), 'VAE')
        return z

    states = {}
    for seed in SEEDS:
        encoded = {}
        videos, _ = panel(seed)
        for offset, rgb in videos.items():
            start = base.clock()
            require(refs[seed][offset] == summary(rgb), 'renderer')
            x = (torch.from_numpy(rgb).permute(0, 3, 1, 2).cuda().float()/255-.5)/.5
            if not offset:
                image = resize_and_center_crop(rgb[0], target_width=dims[1], target_height=dims[0])
                vision = encoder.encode_images(image).last_hidden_state.to(DT).cpu()
                first = encode(x[:1]).cpu()
                require(torch.equal(encode(x[-1:]).cpu(), first), 'current')
            z = encode(x).to(DT).cpu()
            encoded[offset] = z
            log(stage='encode', seed=seed, offset=offset, z=digest(z), vision=digest(vision),
                initial=digest(first), rgb=summary(rgb), frames=[summary(frame) for frame in rgb],
                seconds=base.clock()-start)
        states[seed] = first, vision, encoded
    return states


def call(net, x, kv, s, d, mode):
    view, codes = camera(s, d, mode)
    v = torch.tensor(view[None], device=DEVICE, dtype=DT)
    c = torch.tensor([codes], device=DEVICE, dtype=DT)
    old_v, old_c = base.cameras(mode)
    visits = []
    write = mode == 'write'
    if not write:
        require(torch.equal(v, old_v) and torch.equal(c, old_c), 'query convention')

    def replace(module, args, kwargs):
        require(not visits and kwargs['cache_vision'] == write
                and torch.equal(kwargs['viewmats'], old_v) and torch.equal(kwargs['action'], old_c)
                and torch.all(kwargs['timestep'] == (14. if write else 1000.)).item(), 'native')
        visits.append(mode)
        return args, dict(kwargs, viewmats=v, action=c)

    with net.register_forward_pre_hook(replace, with_kwargs=True):
        result = base.forward(net, x, kv, mode) if write else base.query(net, x, kv, mode)
    require(visits == [mode], 'hook count')
    return result, dict(view=v[0, :, :3, 3].float().tolist(), code=codes)


def layout(net, prompt, seed, state):
    first, vision, encoded = state
    cond = torch.zeros(1, 33, 4, 30, 52, device=DEVICE)
    cond[:, :32, :1] = first.cuda()
    cond[:, 32, 0] = 1
    cache = base.text_cache(net, *prompt, vision.cuda())
    txt = text_hash(cache)
    noise = torch.randn((1, 32, 4, 30, 52), device=DEVICE, dtype=DT,
                        generator=torch.Generator(device=DEVICE).manual_seed(seed))
    target = torch.cat([noise, torch.zeros_like(cond)], 1)
    target_hash = digest(target)
    order = ('left', 'right') if seed % 2 else ('right', 'left')
    for s in (SIGNS if seed % 2 else SIGNS[::-1]):
        for d, a in CELLS:
            if not a:
                reference = {}
                control_d = d
            require(control_d == d, 'reference trajectory')
            z = encoded[s*a].cuda()
            require(all(r[k] is None for r in cache for k in ('k_vision', 'v_vision')), 'stale')
            (kv, hs, duration), info = call(net, torch.cat([z, cond], 1), cache, s, d, 'write')
            require(len(kv) == 54 and text_hash(kv) == txt, 'write')
            meta = dict(seed=seed, s=s, d=d, a=a)
            clone = [t.clone() for t in visual(kv)]
            require(len(clone) == 108 and torch.stack([torch.isfinite(t.view(DT)).all()
                                                       for t in clone]).all().item(), 'cache')
            log(stage='write', **meta, **info, seconds=duration, hidden=[digest(hs[i]) for i in LAYERS],
                z=digest(z), target=target_hash, text=txt, bytes=sum(t.numel() for t in clone))
            del hs
            reads = {}
            for side in order+(order[::-1] if seed == SEEDS[0] else ()):
                (out, seconds), trace = call(net, target, kv, s, d, side)
                require(all(torch.equal(u, v) for u, v in zip(clone, visual(kv), strict=True))
                        and text_hash(kv) == txt and digest(target) == target_hash, 'read mutated input')
                hashes = {i: digest(t) for i, t in out.items()}
                if side in reads:
                    require(reads[side] == hashes, 'query order')
                    log(stage='reverse', **meta, side=side, seconds=seconds, hashes=hashes, **trace)
                else:
                    reads[side] = hashes
                    if not a:
                        reference[side] = out
                    delta = {i: base.symmetric(t, reference[side][i]) for i, t in out.items()}
                    log(stage='query', **meta, side=side, seconds=seconds, hashes=hashes,
                        delta=delta, **trace)
                del out
            del kv, clone
    log(stage='verified', seed=seed)


@torch.no_grad()
def main():
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 43*2**30, 'device')
    refs = preflight()
    log(stage='start', seeds=SEEDS, layers=LAYERS, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(), geometry=sha256((OUT/'geometry.jsonl').read_bytes()).hexdigest())
    torch.manual_seed(426)
    initialize()
    from hyvideo.pipelines.worldplay_video_pipeline import HunyuanVideo_1_5_Pipeline as Pipe
    from hyvideo.models.transformers.worldplay_1_5_transformer import HunyuanVideo_1_5_DiffusionTransformer
    prompt = base.text(Pipe)
    gc.collect()
    torch.cuda.empty_cache()
    states = histories(Pipe, refs)
    gc.collect()
    torch.cuda.empty_cache()
    net = load(HunyuanVideo_1_5_DiffusionTransformer, 'transformer/480p_i2v',
               'ar_distilled_action_model/model.safetensors', DT, action=True)
    require(len(net.double_blocks) == 54 and not net.training, 'backbone')
    for seed in SEEDS:
        layout(net, prompt, seed, states[seed])
    log(stage='end', allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main()
