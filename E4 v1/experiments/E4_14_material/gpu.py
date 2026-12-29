"""Independent HY writes for unique RGB windows. No candidate, world or risk labels."""
import gc
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import time

import numpy as np
import torch

from experiments.E4_01_dit.run import DT, OUT, RUNTIME, digest, initialize, load, log, require
from wms.dit_tap import capture


DEVICE = torch.device('cuda')
LAYERS = (27, 33)
PROMPT = 'A first-person view in a room.'
SEED = 414
INPUTS = dict(rgb=((13, 480, 832, 3), np.uint8), weights=((2, 30, 52), np.float64),
              vision_weights=((2, 27, 27), np.float64), eye=((4,), np.float64))
WIDTHS = dict(vit=1152, vae=32, b27=2048, b33=2048)


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def array_hash(x):
    return sha256(x.tobytes(order='C')).hexdigest()


def read_clip(path):
    raw = path.read_bytes()
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        require(sorted(f.files) == sorted(INPUTS), 'unexpected clip fields')
        data = dict(f)
    for name, (shape, dtype) in INPUTS.items():
        x = data[name]
        require(x.shape == shape and x.dtype == dtype and np.isfinite(x).all(), name)
    require(array_hash(data['rgb']) == path.stem, 'RGB content hash')
    eye = data['eye']
    require(eye[0] == 0. and np.all(np.diff(eye) >= 0.), 'relative forward trajectory')
    for name in ('weights', 'vision_weights'):
        w = data[name]
        require(w.min() >= 0. and w.max() <= 1.+1e-12 and (w.sum((1, 2)) > 0.).all(), name)
    return data, sha256(raw).hexdigest()


def pool(tokens, weights):
    """Weights refer to projected sensor area, not the full receptive field."""
    n = weights.shape[1]*weights.shape[2]
    x = tokens.reshape(n, -1).detach().cpu().double().numpy()
    w = weights.reshape(2, n)
    y = (w @ x) / w.sum(axis=1, keepdims=True)
    require(np.isfinite(y).all(), 'pooled descriptor')
    return y


def text(pipe):
    # Same fixed conditioning as E4.02. Keep the sensor/physics stack off the GPU path.
    enc, _ = pipe._load_text_encoders(str(RUNTIME), DEVICE)
    tokens = enc.text2tokens(PROMPT, data_type='video', max_length=enc.max_length)
    output = enc.encode(tokens, data_type='video', device=DEVICE)
    return output.hidden_state.to(enc.dtype), output.attention_mask.cuda()


def text_cache(net, states, mask, vision):
    empty = [dict(k_txt=None, v_txt=None, k_vision=None, v_vision=None) for _ in net.double_blocks]
    extra = dict(byt5_text_states=torch.zeros(1, 256, 1472, device=DEVICE),
                 byt5_text_mask=torch.zeros(1, 256, device=DEVICE, dtype=torch.int64))
    with torch.autocast('cuda', dtype=DT):
        return net(bi_inference=False, ar_txt_inference=True, ar_vision_inference=False,
                   timestep_txt=torch.zeros(1, device=DEVICE, dtype=DT), text_states=states,
                   encoder_attention_mask=mask, vision_states=vision, mask_type='i2v',
                   extra_kwargs=extra, kv_cache=empty, cache_txt=True)


def encoders(pipe):
    from hyvideo.models.autoencoders.hunyuanvideo_15_vae_w_cache import AutoencoderKLConv3D
    from hyvideo.utils.data_utils import generate_crop_size_list, get_closest_ratio
    vision = pipe._load_vision_encoder(str(RUNTIME), DEVICE)
    buckets = generate_crop_size_list(640, 16)
    dims, _ = get_closest_ratio(480, 832, np.array([round(h/w, 5) for h, w in buckets]), buckets)
    model, processor = vision.model, vision.processor
    patch = model.get_input_embeddings()
    require(tuple(dims) == (480, 832) and vision.dtype == torch.float16 and not model.training,
            'HY image bucket or encoder precision')
    require(processor.do_resize and processor.size == {'height': 384, 'width': 384}
            and not getattr(processor, 'do_center_crop', False), 'SigLIP input mapping')
    require(model.config.image_size == 384 and model.config.patch_size == 14
            and model.config.hidden_size == 1152 and patch.kernel_size == patch.stride == (14, 14)
            and patch.dilation == (1, 1) and patch.padding in ('valid', (0, 0)), 'SigLIP grid')
    vae = load(AutoencoderKLConv3D, 'vae', 'runtime/vae/diffusion_pytorch_model.safetensors', torch.float32)
    log(stage='encoder', bucket=list(dims), vision_size=processor.size, resample=int(processor.resample),
        patch=patch.kernel_size, stride=patch.stride, grid=[27, 27], vision_dtype=str(vision.dtype),
        vae_autocast='torch.float16', latent_dtype=str(DT), aggregate='float64')
    return vision, vae


def encode(path, vision, vae):
    from hyvideo.utils.data_utils import resize_and_center_crop

    def latent(t):
        with torch.autocast('cuda', dtype=torch.float16):
            z = vae.encode(t[None].transpose(1, 2).contiguous()).latent_dist.mode()
            z.mul_(vae.config.scaling_factor)
        require(torch.isfinite(z).all().item(), 'nonfinite VAE')
        return z

    data, file_hash = read_clip(path)
    start = clock()
    rgb, w, vw = data['rgb'], data['weights'], data['vision_weights']
    image = resize_and_center_crop(rgb[0], target_width=832, target_height=480)
    require(np.array_equal(image, rgb[0]), 'unexpected HY crop')
    pixels = vision.processor.preprocess(images=image, return_tensors='pt').to(
        device=vision.model.device, dtype=vision.model.dtype)
    require(tuple(pixels['pixel_values'].shape) == (1, 3, 384, 384), 'SigLIP tensor')
    native = vision.encode_images(pixels).last_hidden_state
    require(native.shape == (1, 729, 1152) and native.dtype == torch.float16, 'SigLIP tokens')
    cond_vision = native.to(DT)
    mid = clock()
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).cuda().float()/255
    x = (x-.5)/.5
    first = latent(x[:1])
    z = latent(x).to(DT)
    require(first.shape == (1, 32, 1, 30, 52) and z.shape == (1, 32, 4, 30, 52), 'VAE clock')
    end = clock()
    desc = dict(vit=pool(native[0], vw), vae=pool(z[0, :, -1].permute(1, 2, 0), w))
    info = dict(clip=path.stem, input_sha256=file_hash, rgb=path.stem, weights=array_hash(w),
                vision_weights=array_hash(vw), weight_sum=w.sum((1, 2)).tolist(),
                vision_weight_sum=vw.sum((1, 2)).tolist(), eye=data['eye'].tolist(),
                pixels=digest(pixels['pixel_values']), vit=digest(native), vision=digest(cond_vision),
                initial=digest(first), z=digest(z), desc={k: array_hash(v) for k, v in desc.items()})
    state = (first.cpu(), cond_vision.cpu(), z.cpu(), w, data['eye'], desc)
    return state, info, dict(seconds=end-start, vit_seconds=mid-start, vae_seconds=end-mid)


def cameras(eye):
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, 2, 3] = .4*eye
    labels = 9*(np.diff(eye, prepend=0.) > 0.).astype(int)
    view = torch.tensor(np.linalg.inv(poses)[None], device=DEVICE, dtype=DT)
    code = torch.tensor(labels[None], device=DEVICE, dtype=DT)
    f = 640*480/720
    k = torch.tensor([[f/832, 0, .5], [0, f/480, .5], [0, 0, 1]], device=DEVICE, dtype=DT)
    return view, code, k.expand(1, 4, 3, 3)


def signature(cache):
    require(len(cache) == 54, 'KV depth')
    h = sha256()
    for row in cache:
        for key in ('k_vision', 'v_vision'):
            t = row[key]
            require(t.dtype == DT and t.shape == (2, 16, 6240, 128), 'KV format')
            h.update(bytes.fromhex(digest(t)))
    return h.hexdigest()


def write(net, prompt, key, state):
    first, vision, z, weights, eye, early = state
    cond = torch.zeros(1, 33, 4, 30, 52, device=DEVICE)
    cond[:, :32, :1] = first.cuda()
    cond[:, 32, 0] = 1
    x = torch.cat([z.cuda(), cond], 1)
    view, code, k = cameras(eye)
    t = torch.full((4,), 14., device=DEVICE)
    hooks = [tuple(block._forward_hooks) for block in net.double_blocks]
    begin = clock()
    cache = text_cache(net, *prompt, vision.cuda())
    start = clock()
    with capture(net.double_blocks, LAYERS, (1, 6240, 2048)) as hs, torch.autocast('cuda', dtype=DT):
        kv = net(bi_inference=False, ar_txt_inference=False, ar_vision_inference=True,
                 timestep=t, timestep_r=None, hidden_states=x, mask_type='i2v',
                 return_dict=False, viewmats=view, Ks=k, action=code, kv_cache=cache,
                 cache_vision=True, rope_temporal_size=4, start_rope_start_idx=0)
    end = clock()
    require(hooks == [tuple(b._forward_hooks) for b in net.double_blocks], 'hook leak')
    require(all(v.dtype == DT for v in hs.values()), 'block precision')
    require(all(row['k_vision'] is None and row['v_vision'] is None for row in cache), 'stale KV')
    desc = dict(early)
    for i in LAYERS:
        desc[f'b{i}'] = pool(hs[i].reshape(4, 30, 52, 2048)[-1], weights)
    after_pool = clock()
    for name, width in WIDTHS.items():
        require(desc[name].shape == (2, width) and desc[name].dtype == np.float64, 'descriptor format')
    info = dict(clip=key, eye=eye.tolist(), view_z=view[0, :, 2, 3].float().tolist(),
                code=code[0].int().tolist(), K=k[0, 0].float().tolist(), view=digest(view),
                z=digest(z), vision=digest(vision), initial=digest(first), kv=signature(kv),
                hidden={str(i): digest(hs[i]) for i in LAYERS},
                desc={n: array_hash(v) for n, v in desc.items()}, sizes={n: v.nbytes for n, v in desc.items()})
    times = dict(seconds=end-start, cache_seconds=start-begin, pool_seconds=after_pool-end,
                 audit_seconds=clock()-after_pool)
    return desc, info, times


@torch.no_grad()
def main():
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 42*2**30, 'device gate')
    start = clock()
    paths = sorted((Path(os.environ['PANEL'])/'clips').glob('*.npz'))
    require(paths and all(re.fullmatch('[0-9a-f]{64}', p.stem) and not p.is_symlink()
                          for p in paths), 'clip directory')
    require(not (OUT/'events.jsonl').exists() and not list(OUT.glob('desc_*.npz')), 'old output')
    torch.manual_seed(SEED)
    initialize()
    from hyvideo.pipelines.worldplay_video_pipeline import HunyuanVideo_1_5_Pipeline as Pipe
    from hyvideo.models.transformers.worldplay_1_5_transformer import HunyuanVideo_1_5_DiffusionTransformer
    log(stage='start', clips=[p.stem for p in paths], layers=LAYERS, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(), seed=SEED, prompt=PROMPT, timestep=14)
    prompt = text(Pipe)
    prompt_hash = [digest(t) for t in prompt]
    gc.collect()
    torch.cuda.empty_cache()
    vision, vae = encoders(Pipe)
    states = {}
    for path in paths:
        state, info, times = encode(path, vision, vae)
        states[path.stem] = state
        log(stage='encode', **info, **times)
        if path == paths[0]:
            duplicate, repeat, timing = encode(path, vision, vae)
            require(info == repeat, 'encoder repeat mismatch')
            log(stage='repeat_encode', same=True, **repeat, **timing)
            del duplicate
    del vision, vae, state
    gc.collect()
    torch.cuda.empty_cache()
    net = load(HunyuanVideo_1_5_DiffusionTransformer, 'transformer/480p_i2v',
               'ar_distilled_action_model/model.safetensors', DT, action=True)
    require(len(net.double_blocks) == 54 and not net.training, 'backbone')
    patch = net.img_in.proj
    require(net.img_in.flatten and tuple(net.patch_size) == (1, 1, 1)
            and patch.kernel_size == patch.stride == (1, 1, 1) and patch.padding == (0, 0, 0)
            and tuple(patch.weight.shape) == (2048, 65, 1, 1, 1), 'time order')
    for path in paths:
        key = path.stem
        state = states.pop(key)
        desc, info, times = write(net, prompt, key, state)
        target = OUT/f'desc_{key}.npz'
        with target.open('xb') as f:
            np.savez(f, **desc)
        with np.load(target, allow_pickle=False) as saved:
            require(sorted(saved.files) == sorted(WIDTHS) and all(
                array_hash(saved[k]) == info['desc'][k] for k in WIDTHS), 'descriptor roundtrip')
        log(stage='write', digest=sha256(target.read_bytes()).hexdigest(), **info, **times)
        if path == paths[0]:
            duplicate, repeat, timing = write(net, prompt, key, state)
            require(info == repeat and all(np.array_equal(duplicate[k], desc[k]) for k in WIDTHS),
                    'write repeat mismatch')
            log(stage='repeat_write', same=True, **repeat, **timing)
            del duplicate
    require(prompt_hash == [digest(t) for t in prompt], 'text mutated')
    log(stage='end', clips=len(paths), writes=len(paths)+1, prompt_hash=prompt_hash,
        allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
        seconds=clock()-start)


if __name__ == '__main__':
    main()
