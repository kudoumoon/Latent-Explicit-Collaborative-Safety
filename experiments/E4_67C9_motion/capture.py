"""C9. One 49-frame observed HY context per history, before action proposals."""
import gc
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import NPW, check, digest, sha, store
from experiments.E4_53_segment.capture import DT, atomic, clock_row, load, telemetry, tensor_sha
from experiments.E4_66C_hy.capture import context, cpu, encode, restore


def manifest(root, pin, start, end):
    data = (root/'index.json').read_bytes()
    check(digest(data) == pin, 'numeric manifest changed')
    entries = json.loads(data)
    expected = {'000'} if (start, end) == (0, 1) and len(entries) == 1 else {
        f'{i:03d}' for i in range(321)}
    check(set(entries) == expected
          and all(re.fullmatch('[0-9a-f]{64}', p) for p in entries.values()), 'roster')
    check(0 <= start < end <= 321, 'capture slice')
    return {f'{i:03d}': entries[f'{i:03d}'] for i in range(start, end)}


def calibration(k, camera, t):
    """624x360 -> 832x480 scales both axes by 4/3 without cropping."""
    check(t.shape == (49,) and np.allclose(t, np.arange(49)/24, atol=1e-7, rtol=0),
          '49 frames at 24 Hz')
    check(k.shape == (3, 3) and np.isfinite(k).all() and k[0, 0] > 0 and k[1, 1] > 0
          and np.allclose(k[:2, 2], [311.5, 179.5], atol=1e-6, rtol=0)
          and np.allclose(k[[0, 1], [1, 0]], 0) and np.allclose(k[2], [0, 0, 1]),
          'pixel centre intrinsics')
    model = k.astype(np.float64)
    model[:2, 2] += .5
    model[:2] /= np.array([[624.], [360.]])
    check(camera.shape == (49, 4, 4) and np.isfinite(camera).all()
          and np.allclose(camera[-1], np.eye(4), atol=1e-5)
          and np.allclose(camera[:, 3], [0, 0, 0, 1]), 'query camera')
    rot = camera[:, :3, :3].astype(np.float64)
    check(np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5)
          and np.allclose(np.linalg.det(rot), 1., atol=1e-5), 'orientation')
    poses = camera[::4].astype(np.float64)
    path = np.linalg.inv(poses[0]) @ poses
    check(np.allclose(poses[0] @ path, poses, atol=1e-6), 'camera round trip')
    path[:, :3, 3] *= .4
    return path, model


def read(path, pin):
    raw = path.read_bytes()
    check(digest(raw) == pin, 'observation digest')
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        check(len(f.files) == 4 and set(f.files) == {'rgb', 'camera_cv', 'K_rgb', 't_s'},
              'observation fields')
        poses, k = calibration(f['K_rgb'], f['camera_cv'], f['t_s'])
        rgb = f['rgb']
    check(rgb.shape == (49, 360, 624, 3) and rgb.dtype == np.uint8, 'native frames')
    return rgb, poses, k


def collect(dit, write, z, pilot):
    """Read the native output in a non-mutating hook. Verify against the official tap."""
    reference = cpu(write()) if pilot else None
    blocks = []

    def after(mod, args, kwargs, output):
        if kwargs.get('ar_vision_inference') and kwargs.get('cache_vision'):
            check(not blocks and kwargs['block_idx'] == 33, 'repeated write')
            check(output[0].shape == (1, 13*30*52, 2048), 'B33 tokens')
            blocks.append(cpu(output[0][0]).view(13, 30, 52, 2048))

    handle = dit.double_blocks[33].register_forward_hook(after, with_kwargs=True)
    try:
        tail = cpu(write())
    finally:
        handle.remove()
    check(len(blocks) == 1 and (reference is None or torch.equal(reference, tail)), 'tap drift')
    h = blocks[0]
    check(z.shape == (1, 32, 13, 30, 52) and h.dtype == z.dtype == tail.dtype == DT
          and z.device.type == 'cpu' and torch.equal(h[-4:], tail), 'latent or tail')
    check(torch.isfinite(z).all() and torch.isfinite(h).all(), 'nonfinite features')
    return {'H': h, 'Z': z[0].permute(1, 2, 3, 0).contiguous()}


@torch.no_grad()
def main(out, root, pin, cache, start, end, failed):
    import world_models.hy_worldplay as hy
    base = Path(os.environ['A'])
    check(Path(hy.__file__).resolve() == (base/NPW/'world_models/hy_worldplay.py').resolve(),
          'adapter path')
    jobs = manifest(root, pin, start, end)
    check(not (out/'done.json').exists() and all(not (out/(i+suffix)).exists() for i in jobs
          for suffix in ('.partial', '.pt', '.json')), 'output exists')
    check(shutil.disk_usage(out).free > 50*2**30+len(jobs)*82*2**20, 'disk reserve')
    torch.manual_seed(453)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(torch.cuda.device_count() == 1, 'device binding')
    device = torch.device('cuda')
    free, total = torch.cuda.mem_get_info()
    cap, required = (int(os.environ[k])*2**20 for k in ('CAP_MIB', 'START_MIB'))
    check(0 < cap <= required <= free, 'admission')
    torch.cuda.set_per_process_memory_fraction(cap/total)
    t0 = time.monotonic()
    print('loading', start, end, free, cap, flush=True)
    vae, vision, dit, head, text = load(hy, base, cache, device)
    points = hy.fixed_points(453, device)
    dit.cpu()
    del head
    torch.cuda.empty_cache()
    stage = {}
    for i, source in jobs.items():
        if failed:
            raise failed[0]
        frames, path, k = read(root/(i+'.npz'), source)
        stage[i] = encode(hy, vae, vision, frames, device), path, k
        print('vision', i, clock_row(t0), flush=True)
        del frames
    vae.cpu()
    vision.cpu()
    del vae, vision
    gc.collect()
    torch.cuda.empty_cache()
    dit.to(device)
    records = {}
    size = 0
    for i, source in jobs.items():
        if failed:
            raise failed[0]
        check(shutil.disk_usage(out).free > 50*2**30, 'disk reserve')
        bundle, path, k = stage.pop(i)
        visual = restore(bundle, device)
        args = (hy, dit, text, visual, path, k, device, points)
        pilot = i == '000'
        state = collect(dit, lambda: context(*args), bundle[0][0], pilot)
        dest = out/(i+'.pt')
        atomic(dest, state)
        size += dest.stat().st_size
        meta = out/(i+'.json')
        store(meta, dict(index=i, source=source, slots=13, frame_ids=list(range(0, 49, 4)),
                         model_k=k.tolist(), visual=bundle[1], native_repeat=pilot,
                         tail=tensor_sha(state['H'][-4:]), sha=sha(dest),
                         bytes=dest.stat().st_size, **clock_row(t0)))
        records[i] = sha(meta)
        print('sealed', i, len(records), size, clock_row(t0), flush=True)
        del visual, args, bundle, state
    check(not stage and records.keys() == jobs.keys(), 'incomplete records')
    store(out/'done.json', dict(input=pin, start=start, end=end, records=records, bytes=size))


if __name__ == '__main__':
    folder, source, pin, cache, start, end = sys.argv[1:]
    with telemetry(Path(folder)) as failure:
        main(Path(folder), Path(source), pin, Path(cache), int(start), int(end), failure)
