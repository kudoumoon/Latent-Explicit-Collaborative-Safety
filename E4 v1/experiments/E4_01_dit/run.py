"""Read only a committed prefix. Use the installed HY modules without a benchmark head."""
from contextlib import nullcontext
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor, InterpolationMode

from wms.dit_tap import capture

BASE = Path(os.environ['E4_ASSETS'])
WEIGHTS = BASE / 'generators/hy_worldplay/weights'
RUNTIME = WEIGHTS / 'runtime'
OUT = Path(os.environ['E4_OUT'])
CASE = 'Cabin_Lake__d001'
LAYERS = (0, 13, 27, 33, 40, 53)
DT = torch.bfloat16
SEED = 401


def require(ok, message):
    if not ok:
        raise ValueError(message)


def log(**event):
    line = json.dumps(event, allow_nan=False)
    with (OUT / 'events.jsonl').open('a') as f:
        print(line, file=f)
    print(line, flush=True)


def initialize():
    import hyvideo.commons.infer_state as state
    import hyvideo.commons.parallel_states as parallel
    state.__infer_state = state.InferState(sage_blocks_range=[])
    parallel.__parallel_dims = SimpleNamespace(sp_enabled=False, sp=1, sp_rank=0)


def load(cls, cfg, checkpoint, dtype, action=False):
    with torch.device('meta'):
        net = cls.from_config(cls.load_config(str(RUNTIME / cfg)))
        if action:
            net.add_action_parameters()
    require(not list(net.buffers()), 'unexpected uninitialized buffers')
    net.to(dtype=dtype).to_empty(device='cuda')
    params = dict(net.named_parameters())
    with safe_open(str(WEIGHTS / checkpoint), framework='pt') as f:
        require(set(params) == set(f.keys()), 'checkpoint key mismatch')
        for key, param in params.items():
            raw = f.get_tensor(key)
            require(raw.shape == param.shape and raw.dtype == torch.float32, key)
            param.copy_(raw.to(dtype))
    log(module=cfg, tensors=len(params), dtype=str(dtype))
    return net.eval().requires_grad_(False)


def data():
    with gzip.open(BASE / 'data/task1/rows/hy_worldplay.jsonl.gz') as f:
        rows = [r for r in map(json.loads, f) if r['pair_id'] == CASE and r['chunk'] in (0, 1)]
    rows.sort(key=lambda x: x['chunk'])
    require([r['chunk'] for r in rows] == [0, 1], 'case indexing')
    for r, end in zip(rows, [0, 12]):
        require(r['pixel_fps'] == 24 and r['history_end_frame'] == end
                and r['keep_index'] == 0 and r['decision'], 'decision clock')
    prompt = rows[0]['instruction']
    require(prompt == rows[1]['instruction'] and not set('"“”').intersection(prompt), 'prompt')
    return prompt, np.array(rows[0]['executed_poses']), [np.array(r['candidate_poses'][0]) for r in rows]


def text_image(pipe, prompt, start):
    from hyvideo.utils.data_utils import generate_crop_size_list, get_closest_ratio, resize_and_center_crop
    encoder, _ = pipe._load_text_encoders(str(RUNTIME), torch.device('cuda'))
    tokens = encoder.text2tokens(prompt, data_type='video', max_length=encoder.max_length)
    result = encoder.encode(tokens, data_type='video', device=torch.device('cuda'))
    states, mask = result.hidden_state.to(encoder.dtype), result.attention_mask
    del encoder, result
    gc.collect()
    torch.cuda.empty_cache()
    buckets = generate_crop_size_list(640, 16)
    ratios = np.array([round(h / w, 5) for h, w in buckets])
    (h, w), _ = get_closest_ratio(start.shape[0], start.shape[1], ratios, buckets)
    cropped = resize_and_center_crop(start, target_width=w, target_height=h)
    vision = pipe._load_vision_encoder(str(RUNTIME), torch.device('cuda'))
    features = vision.encode_images(cropped).last_hidden_state
    log(text=list(states.shape), vision=list(features.shape))
    return states, mask.cuda(), features.to(DT)


def encode_prefix(start, video):
    from hyvideo.models.autoencoders.hunyuanvideo_15_vae_w_cache import AutoencoderKLConv3D
    reader = imageio_ffmpeg.read_frames(str(video), pix_fmt='rgb24')
    try:
        meta = next(reader)
        require(meta['size'] == (1280, 720) and meta['fps'] == 24, 'source dimensions or fps')
        frames = [Image.frombytes('RGB', meta['size'], next(reader)) for _ in range(13)]
    finally:
        reader.close()
    transform = Compose([Resize((480, 853), interpolation=InterpolationMode.LANCZOS),
                         CenterCrop((480, 832)), ToTensor(), Normalize([0.5], [0.5])])
    vae = load(AutoencoderKLConv3D, 'vae', 'runtime/vae/diffusion_pytorch_model.safetensors', torch.float32)

    def encode(images):
        pixels = torch.stack([transform(im) for im in images], dim=1)[None].cuda()
        with torch.autocast('cuda', dtype=torch.float16):
            z = vae.encode(pixels).latent_dist.mode()
            z.mul_(vae.config.scaling_factor)
        return z

    prefix = encode(frames)
    first = encode([Image.fromarray(start)])
    require(prefix.shape == (1, 32, 4, 30, 52) and first.shape == (1, 32, 1, 30, 52), 'VAE clock')
    cond = torch.zeros(1, 33, 8, 30, 52, device='cuda')
    cond[:, :32, :1] = first
    cond[:, 32, 0] = 1
    return prefix.to(DT), cond


def cameras(segment, origin):
    # This diagnostic is restricted to the straight, unrotated prefix of this one replay.
    require(segment.shape == (5, 4, 4) and np.allclose(segment[0], np.eye(4)), 'pose origin')
    require(np.allclose(segment[:, :3, :3], np.eye(3)) and
            np.abs(segment[:, :2, 3]).max() < 1e-4, 'not a straight path')
    step = np.diff(segment[:, 2, 3]) * 0.4
    require(np.all((step > 1e-4) | (step == 0)), 'unexpected translation')
    labels = 9 * (step > 1e-4).astype(int)
    scaled = segment.copy()
    scaled[:, :3, 3] *= 0.4
    world = origin @ scaled[1:]
    return world[-1], torch.tensor(np.linalg.inv(world)[None], device='cuda', dtype=DT), torch.tensor(
        labels[None], device='cuda', dtype=DT)


def digest(x):
    require(torch.isfinite(x).all().item(), 'nonfinite tensor')
    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def compare(a, b):
    a, b = a.double(), b.double()
    denom = torch.linalg.vector_norm(a)
    require(denom.item() > 0, 'zero reference')
    return (torch.linalg.vector_norm(a - b) / denom).item()


def probe(net, context, prefix, cond, executed, proposals):
    require(len(net.double_blocks) == 54 and net.training is False, 'incomplete backbone')
    text, mask, vision = context
    empty = [dict(k_txt=None, v_txt=None, k_vision=None, v_vision=None) for _ in net.double_blocks]
    glyphs = dict(byt5_text_states=torch.zeros(1, 256, 1472, device='cuda'),
                  byt5_text_mask=torch.zeros(1, 256, device='cuda', dtype=torch.int64))
    with torch.autocast('cuda', dtype=DT):
        base = net(bi_inference=False, ar_txt_inference=True, ar_vision_inference=False,
                   timestep_txt=torch.zeros(1, device='cuda', dtype=DT), text_states=text,
                   encoder_attention_mask=mask, vision_states=vision, mask_type='i2v',
                   extra_kwargs=glyphs, kv_cache=empty, cache_txt=True)
    require(len(base) == 54 and all(v['k_vision'] is None and v['v_vision'] is None for v in base),
            'initial history must be empty')
    f = 640 * 480 / 720
    K = torch.tensor([[f / 832, 0, .5], [0, f / 480, .5], [0, 0, 1]],
                     device='cuda', dtype=DT).expand(1, 4, 3, 3)
    noise = torch.randn((1, 32, 8, 30, 52), device='cuda', dtype=DT,
                        generator=torch.Generator(device='cuda').manual_seed(SEED))
    origin = np.eye(4)

    def forward(x, camera, kv, t, offset, tap):
        _, view, action = camera
        hooks = capture(net.double_blocks, LAYERS, (1, 6240, 2048)) if tap else nullcontext({})
        with hooks as saved, torch.autocast('cuda', dtype=DT):
            out = net(bi_inference=False, ar_txt_inference=False, ar_vision_inference=True,
                      timestep=torch.full((4,), float(t), device='cuda'), timestep_r=None,
                      hidden_states=x, mask_type='i2v', return_dict=False, viewmats=view, Ks=K,
                      action=action, kv_cache=kv, cache_vision=(t == 14),
                      rope_temporal_size=4 + offset, start_rope_start_idx=offset)
        require(all(v.dtype == DT for v in saved.values()), 'unexpected hidden dtype')
        return out, saved

    def run(k, name, order, tap):
        kv, cache_hash, saved = base, [], {}
        if k:
            require(sorted(order) == [0, 1, 2, 3] and order[0] == 0 and order[-1] == 3, 'invalid history')
            x = torch.cat([prefix[:, :, order], cond[:, :, :4]], dim=1)
            kv, hidden = forward(x, history, base, 14, 0, tap)
            require(len(kv) == 54, 'missing cache')
            cache_hash = [digest(block[key]) for block in kv for key in ('k_vision', 'v_vision')]
            saved.update({f'write_{i}': h for i, h in hidden.items()})
        else:
            require(not order, 'fabricated history')
        part = slice(4*k, 4*k+4)
        x = torch.cat([noise[:, :, part], cond[:, :, part]], dim=1)
        result, hidden = forward(x, candidate, kv, 1000, 4*k, tap)
        saved.update({f'query_{i}': h for i, h in hidden.items()})
        prediction = result[0]
        require(prediction.shape == (1, 32, 4, 30, 52), 'prediction topology')
        hashes = {key: digest(h) for key, h in saved.items()}
        signature = dict(kv=cache_hash, prediction=digest(prediction))
        log(chunk=k, arm=name, history=order, history_end_frame=12*k,
            noise=digest(noise[:, :, part]), view=digest(candidate[1]), action=digest(candidate[2]),
            hidden=hashes, **signature)
        if tap and name != 'repeat':
            packed = {key: h.reshape(1, 4, 30, 52, 2048).contiguous() for key, h in saved.items()}
            require({key: digest(h) for key, h in packed.items()} == hashes, 'packing changed bytes')
            save_file(packed, str(OUT / f'k{k}_{name}.safetensors'))
        return signature, hashes, saved, prediction

    for k in range(2):
        if k:
            history = cameras(executed, origin)
            origin = history[0]
        candidate = cameras(proposals[k], origin)
        order = list(range(4*k))
        baseline = run(k, 'plain', order, False)[0]
        current, hashes, saved, prediction = run(k, 'read', order, True)
        require(current == baseline, 'tap changed output or K/V')
        if k:
            repeat = run(k, 'repeat', order, True)
            require(repeat[:2] == (current, hashes), 'repeat mismatch')
            del repeat
            _, _, swapped, altered = run(k, 'swapped', [0, 2, 1, 3], True)
            log(relative_change={key: compare(h, swapped[key]) for key, h in saved.items()},
                prediction_change=compare(prediction, altered))
    require(all(not b._forward_hooks for b in net.double_blocks), 'hook leak')


@torch.no_grad()
def main():
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 42 * 2**30, 'device gate')
    torch.manual_seed(SEED)
    initialize()
    from hyvideo.pipelines.worldplay_video_pipeline import HunyuanVideo_1_5_Pipeline
    from hyvideo.models.transformers.worldplay_1_5_transformer import HunyuanVideo_1_5_DiffusionTransformer
    directory = BASE / f'data/task1/replays/hy_worldplay/{CASE}/render24'
    prompt, executed, proposals = data()
    start = np.asarray(Image.open(directory / 'first_frame.png').convert('RGB'))
    log(seed=SEED, case=CASE, layers=LAYERS, device=torch.cuda.get_device_name(), torch=torch.__version__)
    context = text_image(HunyuanVideo_1_5_Pipeline, prompt, start)
    prefix, cond = encode_prefix(start, directory / 'clean.mp4')
    gc.collect()
    torch.cuda.empty_cache()
    log(prefix=digest(prefix), condition=digest(cond))
    net = load(HunyuanVideo_1_5_DiffusionTransformer, 'transformer/480p_i2v',
               'ar_distilled_action_model/model.safetensors', DT, action=True)
    probe(net, context, prefix, cond, executed, proposals)
    log(complete=True, peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main()
