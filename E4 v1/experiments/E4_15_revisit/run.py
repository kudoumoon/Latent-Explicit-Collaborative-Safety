"""Frozen HY first-step predictions. Reference encoding is a separate invocation."""
import gc
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_01_dit.run import DT, LAYERS, OUT, digest, initialize, load, log, require
from experiments.E4_02_history import run as base


SEEDS = tuple(range(41501, 41513))
WORLDS = ('O', 'L', 'R', 'B')
SIDES = ('left', 'right')
ORDER = tuple((s, n) for s in SIDES for n in (0, 1))
SHAPE = (32, 4, 30, 52)
PANEL = Path(os.environ['PANEL'])
DEVICE = base.DEVICE
VISION = ('k_vision', 'v_vision')
F = 640*480/720
K = [[F/832, 0., .5], [0., F/480, .5], [0., 0., 1.]]


def check_camera(kwargs, write):
    calibrated = torch.tensor(K, device=DEVICE, dtype=DT).expand(1, 4, 3, 3)
    require(torch.equal(kwargs['Ks'], calibrated) and kwargs['Ks'].dtype == DT
            and kwargs['cache_vision'] == write
            and torch.all(kwargs['timestep'] == (14. if write else 1000.)).item(), 'camera or time')


def read(path, length):
    require(not path.is_symlink(), 'linked clip')
    raw = path.read_bytes()
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        require(archive.files == ['rgb'], 'unexpected sensor fields')
        rgb = archive['rgb']
    require(rgb.dtype == np.uint8 and rgb.shape == (length, 480, 832, 3), 'sensor')
    info = dict(file_sha256=sha256(raw).hexdigest(), rgb=sha256(rgb.tobytes()).hexdigest(),
                first=sha256(rgb[0].tobytes()).hexdigest(), last=sha256(rgb[-1].tobytes()).hexdigest())
    return rgb, info


def save(path, t):
    require(tuple(t.shape) == SHAPE and t.dtype in (DT, torch.float16, torch.float32),
            'unexpected native output')
    native = digest(t)
    x = t.float().cpu().contiguous().numpy()
    with path.open('xb') as f:
        np.save(f, x, allow_pickle=False)
    raw = path.read_bytes()
    y = np.load(BytesIO(raw), allow_pickle=False)
    require(y.dtype == np.float32 and y.shape == SHAPE and y.tobytes() == x.tobytes(),
            'failed output round trip')
    return dict(dtype=str(t.dtype), native=native, array=sha256(x.tobytes()).hexdigest(),
                digest=sha256(raw).hexdigest())


def load_vae():
    from hyvideo.models.autoencoders.hunyuanvideo_15_vae_w_cache import AutoencoderKLConv3D
    return load(AutoencoderKLConv3D, 'vae', 'runtime/vae/diffusion_pytorch_model.safetensors',
                torch.float32)


def normalize(rgb):
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).cuda().float()/255
    return (x-.5)/.5


def encode(vae, frames):
    with torch.autocast('cuda', dtype=torch.float16):
        z = vae.encode(frames[None].transpose(1, 2).contiguous()).latent_dist.mode()
        z.mul_(vae.config.scaling_factor)
    require(z.shape == (1, 32, 1+(len(frames)-1)//4, 30, 52) and torch.isfinite(z).all().item(),
            'invalid VAE output')
    return z


def histories(pipe):
    from hyvideo.utils.data_utils import generate_crop_size_list, get_closest_ratio, resize_and_center_crop
    encoder = pipe._load_vision_encoder(str(base.RUNTIME), DEVICE)
    buckets = generate_crop_size_list(640, 16)
    dims, _ = get_closest_ratio(480, 832, np.array([round(h/w, 5) for h, w in buckets]), buckets)
    require(tuple(dims) == (480, 832), 'unexpected image bucket')
    vae = load_vae()
    states = {}
    for seed in SEEDS:
        videos = {}
        for world in WORLDS:
            start = base.clock()
            rgb, info = read(PANEL/'past'/f'{seed}_{world}.npz', 13)
            x = normalize(rgb)
            if world == 'O':
                common = info['first']
                image = resize_and_center_crop(rgb[0], target_width=dims[1], target_height=dims[0])
                vision = encoder.encode_images(image).last_hidden_state.to(DT).cpu()
                first = encode(vae, x[:1]).cpu()
                require(torch.equal(encode(vae, x[-1:]).cpu(), first), 'current frame encoding')
            require(common == info['first'] == info['last'], 'unmatched history endpoints')
            z = encode(vae, x).to(DT).cpu()
            videos[world] = z
            log(stage='encode', seed=seed, world=world, z=digest(z), vision=digest(vision),
                initial=digest(first), seconds=base.clock()-start, **info)
        states[seed] = first, vision, videos
    return states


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


def probe(net, target, kv, side):
    """Retain D01's entire forward except for this registered return trajectory."""
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    x = (-1 if side == 'left' else 1)*np.array([.23, .46, .23, 0.])
    poses[:, 0, 3] = .4*x
    view = torch.tensor(np.linalg.inv(poses)[None], device=DEVICE, dtype=DT)
    codes = np.where(np.diff(x, prepend=0.) > 0., 27, 36)
    action = torch.tensor(codes[None], device=DEVICE, dtype=DT)
    original, code = base.cameras(side)
    visits = []

    def substitute(module, args, kwargs):
        check_camera(kwargs, False)
        require(not visits and not kwargs['cache_vision'] and torch.equal(kwargs['viewmats'], original)
                and torch.equal(kwargs['action'], code), 'unexpected candidate')
        visits.append(side)
        return args, dict(kwargs, viewmats=view, action=action)

    with net.register_forward_pre_hook(substitute, with_kwargs=True):
        result, seconds = base.query(net, target, kv, side)
    require(visits == [side], 'camera intervention')
    return result, seconds, view[0, :, 0, 3].float().tolist(), action[0].int().tolist()


def layout(net, prompt, seed, state):
    first, vision, videos = state
    cond = torch.zeros(1, 33, 4, 30, 52, device=DEVICE)
    cond[:, :32, :1] = first.cuda()
    cond[:, 32, 0] = 1
    cache = base.text_cache(net, *prompt, vision.cuda())
    text = text_hash(cache)
    targets = {}
    for n in (0, 1):
        noise_seed = seed + 100000*n
        noise = torch.randn((1, *SHAPE), device=DEVICE, dtype=DT,
                            generator=torch.Generator(device=DEVICE).manual_seed(noise_seed))
        target = torch.cat([noise, torch.zeros_like(cond)], 1)
        targets[n] = (target, dict(noise_seed=noise_seed, noise=digest(noise), input=digest(target)))
    order = ORDER if seed % 2 else ORDER[::-1]
    view, action = base.cameras('write')

    def check_write(module, args, kwargs):
        check_camera(kwargs, True)
        require(torch.equal(kwargs['viewmats'], view) and torch.equal(kwargs['action'], action),
                'history camera')

    for world in WORLDS:
        require(all(row[k] is None for row in cache for k in VISION) and text_hash(cache) == text,
                'stale history')
        z = videos[world].cuda()
        x = torch.cat([z, cond], 1)
        original = digest(x)
        with net.register_forward_pre_hook(check_write, with_kwargs=True):
            kv, hs, duration = base.forward(net, x, cache, 'write')
        require(digest(x) == original and text_hash(kv) == text_hash(cache) == text
                and all(row[k] is None for row in cache for k in VISION), 'write changed inputs')
        signature = base.signature(kv)
        snapshot = [v.clone() for v in visual(kv)]
        shared = dict(seed=seed, world=world, kv=signature, text=text)
        log(stage='write', z=digest(z), input=original, seconds=duration,
            hidden=[digest(hs[i]) for i in LAYERS], view_z=view[0, :, 2, 3].float().tolist(),
            code=action[0].int().tolist(), **shared)
        reads = {}
        for repeat in range(2 if seed == SEEDS[0] else 1):
            for side, n in (order[::-1] if repeat else order):
                target, info = targets[n]
                require(digest(target) == info['input'], 'changed query input')
                result, seconds, pose, code = probe(net, target, kv, side)
                require(digest(target) == info['input'] and text_hash(kv) == text and
                        all(torch.equal(a, b) for a, b in zip(snapshot, visual(kv), strict=True)),
                        'query changed inputs or KV')
                hashes = {k: digest(t) for k, t in result.items()}
                event = dict(**shared, **info, side=side, n=n, seconds=seconds, hashes=hashes,
                             view_x=pose, code=code)
                output = result['output'][0]
                path = OUT/f'pred_{seed}_{world}_{side}_{n}.npy'
                if repeat:
                    reference, saved = reads[side, n]
                    require(hashes == reference and str(output.dtype) == saved['dtype'] and
                            digest(output.float()) == saved['array'], 'reverse mismatch')
                    log(stage='reverse', same=True, **event, **saved)
                else:
                    saved = save(path, output)
                    reads[side, n] = hashes, saved
                    log(stage='query', **event, **saved)
                del result, output
        del kv, snapshot, hs


def predict():
    from hyvideo.pipelines.worldplay_video_pipeline import HunyuanVideo_1_5_Pipeline as Pipe
    from hyvideo.models.transformers.worldplay_1_5_transformer import HunyuanVideo_1_5_DiffusionTransformer
    require(not (OUT/'events.jsonl').exists() and not list(OUT.glob('pred_*.npy')), 'old predictions')
    start = base.clock()
    log(stage='start', seeds=SEEDS, worlds=WORLDS, sides=SIDES, layers=LAYERS, prompt=base.PROMPT,
        K_nominal=K, K_bf16=torch.tensor(K, device=DEVICE, dtype=DT).float().tolist(),
        torch=torch.__version__, gpu=torch.cuda.get_device_name(), write_t=14, query_t=1000)
    prompt = base.text(Pipe)
    prompt_hash = [digest(x) for x in prompt]
    gc.collect()
    torch.cuda.empty_cache()
    states = histories(Pipe)
    gc.collect()
    torch.cuda.empty_cache()
    net = load(HunyuanVideo_1_5_DiffusionTransformer, 'transformer/480p_i2v',
               'ar_distilled_action_model/model.safetensors', DT, action=True)
    require(len(net.double_blocks) == 54 and not net.training, 'backbone')
    for seed in SEEDS:
        layout(net, prompt, seed, states.pop(seed))
    require([digest(x) for x in prompt] == prompt_hash, 'text input changed')
    log(stage='end', allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
        seconds=base.clock()-start, prompt_hash=prompt_hash)


def targets():
    events = (OUT/'events.jsonl').read_bytes()
    require(json.loads(events.splitlines()[-1])['stage'] == 'end' and
            len(list(OUT.glob('pred_*.npy'))) == 192 and not list(OUT.glob('target_*.npy')),
            'prediction job incomplete or target exists')
    start = base.clock()
    log(stage='targets_start', prediction_events=sha256(events).hexdigest(), torch=torch.__version__,
        gpu=torch.cuda.get_device_name())
    vae = load_vae()
    for seed in SEEDS:
        for side in SIDES:
            for bit in (0, 1):
                begin = base.clock()
                rgb, info = read(PANEL/'future'/f'{seed}_{side}_{bit}.npz', 17)
                # Only the shared current image and the candidate continuation enter this encoder.
                z = encode(vae, normalize(rgb))
                seconds = base.clock()-begin
                saved = save(OUT/f'target_{seed}_{side}_{bit}.npy', z[0, :, 1:])
                log(stage='target', seed=seed, side=side, bit=bit, seconds=seconds, **info, **saved)
    log(stage='targets_end', allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(), seconds=base.clock()-start)


@torch.no_grad()
def main():
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 42*2**30, 'device gate')
    torch.manual_seed(402)
    initialize()
    if sys.argv[1:] == ['targets']:
        targets()
    else:
        require(not sys.argv[1:], 'unexpected mode')
        predict()


if __name__ == '__main__':
    main()
