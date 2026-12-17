"""Frozen full-depth HY probe. No physics labels, fitted heads or benchmark code."""
import gc
from hashlib import sha256
import time

import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool2d

from experiments.E4_01_dit.run import (DT, LAYERS, OUT, RUNTIME, digest, initialize,
                                      load, log, require)
from experiments.E4_02_history.scene import Y, render
from wms.dit_tap import capture

SEEDS = tuple(range(40201, 40213))
WORLDS = 'OLR'
PROMPT = 'A first-person view in a room.'
DEVICE = torch.device('cuda')


def cameras(mode):
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    if mode == 'write':
        poses[:, 2, 3] = .4 * Y[::4]
        require(np.allclose(poses[:, 2, 3], [0, -.21, -.21, 0]), 'trajectory')
        labels = [0, 18, 0, 9]
    else:
        direction, code = {'left': (-1, 36), 'right': (1, 27)}[mode]
        poses[:, 0, 3] = .4 * direction * .92 * np.arange(1, 5) / 4
        labels = [code]*4
    return (torch.tensor(np.linalg.inv(poses)[None], device=DEVICE, dtype=DT),
            torch.tensor([labels], device=DEVICE, dtype=DT))


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def pool(frames):
    # T,C,H,W -> T,C,6,8
    return adaptive_avg_pool2d(frames.float(), (6, 8)).cpu().numpy()


def cells(tokens):
    require(tokens.shape == (1, 6240, 2048) and torch.isfinite(tokens).all().item(), 'invalid tokens')
    return tokens.float().reshape(4, 2, 15, 2, 26, 2048).mean((2, 4)).cpu().numpy()


def text(pipe):
    enc, _ = pipe._load_text_encoders(str(RUNTIME), DEVICE)
    tokens = enc.text2tokens(PROMPT, data_type='video', max_length=enc.max_length)
    output = enc.encode(tokens, data_type='video', device=DEVICE)
    return output.hidden_state.to(enc.dtype), output.attention_mask.cuda()


def prepare(pipe):
    from hyvideo.models.autoencoders.hunyuanvideo_15_vae_w_cache import AutoencoderKLConv3D
    from hyvideo.utils.data_utils import generate_crop_size_list, get_closest_ratio, resize_and_center_crop
    vision = pipe._load_vision_encoder(str(RUNTIME), DEVICE)
    buckets = generate_crop_size_list(640, 16)
    dims, _ = get_closest_ratio(480, 832, np.array([round(h/w, 5) for h, w in buckets]), buckets)
    vae = load(AutoencoderKLConv3D, 'vae', 'runtime/vae/diffusion_pytorch_model.safetensors', torch.float32)

    def encode(t):
        with torch.autocast('cuda', dtype=torch.float16):
            z = vae.encode(t[None].transpose(1, 2).contiguous()).latent_dist.mode()
            z.mul_(vae.config.scaling_factor)
        require(torch.isfinite(z).all().item(), 'VAE nonfinite')
        return z

    for seed in SEEDS:
        shared = {}
        for w in WORLDS:
            start = clock()
            video = render(seed, w)
            require(video.shape == (13, 480, 832, 3) and video.dtype == np.uint8, 'input')
            x = torch.from_numpy(video).permute(0, 3, 1, 2).cuda().float()/255
            x = (x - .5)/.5
            if w == 'O':
                original = video
                image = resize_and_center_crop(video[0], target_width=dims[1], target_height=dims[0])
                shared['vision'] = vision.encode_images(image).last_hidden_state.to(DT).cpu()
                shared['first'] = encode(x[:1]).cpu()
                current = encode(x[-1:])
                require(torch.equal(current.cpu(), shared['first']), 'first vs last encoding')
                shared['current'] = pool(current[0].transpose(0, 1))
            diff = (original != video).any(-1)
            area = diff.sum((1, 2))
            require(not area[[0, 1, 11, 12]].any(), 'visible at boundary')
            if w != 'O':
                require(np.all(area[[4, 8]] > 0), 'history missing')
                require(not (diff[:, :, 416:] if w == 'L' else diff[:, :, :416]).any(), 'wrong side')
            z = encode(x).to(DT)
            require(z.shape == (1, 32, 4, 30, 52), 'latent clock')
            np.savez(OUT / f'input_{seed}_{w}.npz', z=z.cpu().view(torch.int16).numpy(), rgb=pool(x),
                     vae=pool(z[0].transpose(0, 1)), current=shared['current'])
            log(stage='encode', seed=seed, world=w, seconds=clock()-start, changed=area.tolist(),
                rgb=sha256(video.tobytes()).hexdigest(), z=digest(z), last=digest(z[:, :, -1]),
                initial=digest(shared['first']), vision=digest(shared['vision']))
        np.savez(OUT/f'fixed_{seed}.npz', image=shared['first'].numpy(),
                 vision=shared['vision'].view(torch.int16).numpy())


def text_cache(net, text_states, mask, vision):
    empty = [dict(k_txt=None, v_txt=None, k_vision=None, v_vision=None) for _ in net.double_blocks]
    glyphs = dict(byt5_text_states=torch.zeros(1, 256, 1472, device=DEVICE),
                  byt5_text_mask=torch.zeros(1, 256, device=DEVICE, dtype=torch.int64))
    with torch.autocast('cuda', dtype=DT):
        return net(bi_inference=False, ar_txt_inference=True, ar_vision_inference=False,
                   timestep_txt=torch.zeros(1, device=DEVICE, dtype=DT), text_states=text_states,
                   encoder_attention_mask=mask, vision_states=vision, mask_type='i2v',
                   extra_kwargs=glyphs, kv_cache=empty, cache_txt=True)


def forward(net, x, kv, mode):
    write = mode == 'write'
    f = 640 * 480 / 720
    K = torch.tensor([[f/832, 0, .5], [0, f/480, .5], [0, 0, 1]],
                     device=DEVICE, dtype=DT).expand(1, 4, 3, 3)
    view, labels = cameras(mode)
    t = torch.full((4,), 14. if write else 1000., device=DEVICE)
    start = clock()
    with capture(net.double_blocks, LAYERS, (1, 6240, 2048)) as hs, torch.autocast('cuda', dtype=DT):
        output = net(bi_inference=False, ar_txt_inference=False, ar_vision_inference=True,
                     timestep=t, timestep_r=None, hidden_states=x, mask_type='i2v',
                     return_dict=False, viewmats=view, Ks=K, action=labels, kv_cache=kv,
                     cache_vision=write, rope_temporal_size=4 if write else 8,
                     start_rope_start_idx=0 if write else 4)
    elapsed = clock() - start
    require(all(v.dtype == DT for v in hs.values()), 'unexpected hidden precision')
    return output, hs, elapsed


def signature(kv):
    require(len(kv) == 54, 'KV depth')
    h = sha256()
    for block in kv:
        for key in ('k_vision', 'v_vision'):
            h.update(bytes.fromhex(digest(block[key])))
    return h.hexdigest()


def symmetric(a, b):
    a, b = a.double(), b.double()
    norm = torch.linalg.vector_norm
    diff, na, nb = [norm(x).item() for x in (a-b, a, b)]
    return dict(delta=2*diff/(na+nb), diff=diff, na=na, nb=nb)


def query(net, noise, kv, side):
    result, hs, elapsed = forward(net, noise, kv, side)
    require(result[0].shape == (1, 32, 4, 30, 52), 'prediction shape')
    return {**{str(i): v for i, v in hs.items()}, 'output': result[0]}, elapsed


def layout(net, prompt, seed):
    with np.load(OUT/f'fixed_{seed}.npz') as fixed:
        image = torch.from_numpy(fixed['image']).cuda()
        vision = torch.from_numpy(fixed['vision']).view(DT).cuda()
    cond = torch.zeros(1, 33, 4, 30, 52, device=DEVICE)
    cond[:, :32, :1] = image
    cond[:, 32, 0] = 1
    base = text_cache(net, *prompt, vision)
    noise = torch.randn((1, 32, 4, 30, 52), device=DEVICE, dtype=DT,
                        generator=torch.Generator(device=DEVICE).manual_seed(seed))
    target = torch.cat([noise, torch.zeros_like(cond)], 1)
    sides = ['left', 'right'] if seed % 2 else ['right', 'left']
    control = {}
    for w in WORLDS:
        with np.load(OUT/f'input_{seed}_{w}.npz') as data:
            z = torch.from_numpy(data['z']).view(DT).cuda()
            features = {k: data[k] for k in ('rgb', 'vae', 'current')}
        features['rgb_now'] = features['rgb'][-1]
        features['vae_last'] = features['vae'][-1]
        require(all(row['k_vision'] is None and row['v_vision'] is None for row in base), 'stale history')
        kv, hs, duration = forward(net, torch.cat([z, cond], 1), base, 'write')
        before = signature(kv)
        for i in LAYERS:
            features[f'write_{i}'] = cells(hs[i])
            for kind in ('k', 'v'):
                raw = kv[i][kind + '_vision']
                require(raw.shape == (2, 16, 6240, 128), 'KV shape')
                features[f'{kind}_{i}'] = cells(raw[:1].transpose(1, 2).reshape(1, 6240, 2048))
        log(stage='write', seed=seed, world=w, seconds=duration, kv=before, noise=digest(noise),
            z=digest(z), hidden=[digest(hs[i]) for i in LAYERS])
        reads = {}
        for side in sides:
            current, elapsed = query(net, target, kv, side)
            require(signature(kv) == before, "query mutated visual KV")
            reads[side] = {i: digest(t) for i, t in current.items()}
            if w == 'O':
                control[side] = current
            delta = {i: symmetric(t, control[side][i]) for i, t in current.items()}
            for i in LAYERS:
                features[f'{side}_{i}'] = cells(current[str(i)])
            log(stage='query', seed=seed, world=w, side=side, seconds=elapsed, delta=delta,
                hashes=reads[side], kv=before)
        if seed == SEEDS[0]:
            for side in reversed(sides):
                repeated, elapsed = query(net, target, kv, side)
                require(signature(kv) == before, "reverse mutated visual KV")
                require(reads[side] == {i: digest(t) for i, t in repeated.items()}, 'order mismatch')
                log(stage='reverse', seed=seed, world=w, side=side, seconds=elapsed, same=True, kv=before)
        require(all(np.isfinite(x).all() for x in features.values()), 'invalid readouts')
        filename = OUT / f'features_{seed}_{w}.npz'
        np.savez(filename, **features)
        log(stage='saved', seed=seed, world=w, digest=sha256(filename.read_bytes()).hexdigest(),
            sizes={k: v.nbytes for k, v in features.items()}, kv_unchanged=True)
        del kv, hs
    print('layout complete', seed, flush=True)


@torch.no_grad()
def main():
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 42 * 2**30, 'device gate')
    torch.manual_seed(402)
    initialize()
    from hyvideo.pipelines.worldplay_video_pipeline import HunyuanVideo_1_5_Pipeline as Pipe
    from hyvideo.models.transformers.worldplay_1_5_transformer import HunyuanVideo_1_5_DiffusionTransformer
    log(stage='start', seeds=SEEDS, layers=LAYERS, torch=torch.__version__, gpu=torch.cuda.get_device_name())
    prompt = text(Pipe)
    gc.collect()
    torch.cuda.empty_cache()
    prepare(Pipe)
    gc.collect()
    torch.cuda.empty_cache()
    net = load(HunyuanVideo_1_5_DiffusionTransformer, 'transformer/480p_i2v',
               'ar_distilled_action_model/model.safetensors', DT, action=True)
    require(len(net.double_blocks) == 54 and not net.training, 'backbone')
    for seed in SEEDS:
        layout(net, prompt, seed)
    log(stage='end', allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main()
