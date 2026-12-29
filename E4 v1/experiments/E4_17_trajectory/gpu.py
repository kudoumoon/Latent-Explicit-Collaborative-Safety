"""FP64 CUDA sweep of observed points only, one independent result per frame."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np


SHAPES = dict(depth=(13, 60, 80), valid=(13, 60, 80), K=(13, 3, 3),
              camera_to_world=(13, 4, 4), paths=(16, 2, 3))


def _read(path):
    if path.is_symlink():
        raise ValueError('linked input')
    raw = path.read_bytes()
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        if sorted(z.files) != sorted(SHAPES):
            raise ValueError('unexpected sensor fields')
        data = {key: z[key] for key in SHAPES}
    for key, shape in SHAPES.items():
        a = data[key]
        if a.shape != shape or a.dtype != (np.bool_ if key == 'valid' else np.float64):
            raise ValueError(('input shape or precision', key))
        if not np.isfinite(a).all():
            raise ValueError(('nonfinite input', key))
    k, t, p = data['K'], data['camera_to_world'], data['paths']
    r = t[:, :3, :3]
    if (np.any(k[:, (0, 1), (0, 1)] <= 0) or np.any(k[:, (0, 1), (1, 0)] != 0)
            or np.any(k[:, 2] != [0., 0., 1.]) or np.any(t[:, 3] != [0., 0., 0., 1.])
            or np.any(np.linalg.det(r) <= 0.)
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1.e-5, rtol=0.)):
        raise ValueError('invalid calibration')
    if np.any(p[:, 0, 2] != p[:, 1, 2]):
        raise ValueError('non-horizontal proposal')
    return data, sha256(raw).hexdigest()


def _squared(data, index):
    """Elementwise FP64 arithmetic on CUDA tensors. Also exercised on NumPy fixtures."""
    k, t = data['K'], data['camera_to_world']
    d = data['depth'].reshape(13, -1)
    mask = data['valid'].reshape(13, -1) & (d > .05)
    x = (index % 80 - k[:, 0, 2, None])*d/k[:, 0, 0, None]
    y = (k[:, 1, 2, None] - index // 80)*d/k[:, 1, 1, None]

    def world(i):
        return (x*t[:, i, 0, None] + y*t[:, i, 1, None]
                - d*t[:, i, 2, None] + t[:, i, 3, None])

    p = data['paths']
    a = p[:, 0, :, None, None]
    v = p[:, 1, :, None, None]-a
    dx, dy = world(0)-a[:, 0], world(1)-a[:, 1]
    dz = (abs(world(2)-a[:, 2])-.30).clip(0., None)
    length2 = v[:, 0]**2 + v[:, 1]**2
    # For a stationary segment the numerator is zero and the projection is its start.
    fraction = ((dx*v[:, 0]+dy*v[:, 1])/(length2+(length2 == 0.))).clip(0., 1.)
    return (dx-v[:, 0]*fraction)**2 + (dy-v[:, 1]*fraction)**2 + dz**2, mask


def _minima(tensors, index):
    squared, mask = _squared(tensors, index)
    squared.masked_fill_(~mask[None], float('inf'))
    minima, pixels = squared.min(dim=2)
    gaps = minima.sqrt()-.20
    counts = mask.sum(1)
    pixels = pixels.masked_fill(counts[None] == 0, -1)
    return gaps, pixels, counts


def _sweep(torch, data, reverse=False):
    wall = perf_counter()
    tensors = {k: torch.as_tensor(a, device='cuda') for k, a in data.items()}
    if reverse:
        tensors = {k: a.flip(0) for k, a in tensors.items()}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    gaps, pixels, counts = _minima(tensors, torch.arange(4800, device='cuda'))
    end.record()
    if reverse:
        gaps, pixels, counts = gaps.flip((0, 1)), pixels.flip((0, 1)), counts.flip(0)
    result = tuple(a.cpu().numpy() for a in (gaps, pixels, counts))
    elapsed = perf_counter()-wall
    if result[0].dtype != np.float64 or result[1].dtype != np.int64:
        raise ValueError('unexpected result precision')
    return result, dict(kernel_ms=start.elapsed_time(end), transfer_and_sweep_s=elapsed)


def _json(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _pack(result):
    gaps, pixels, counts = result
    if (gaps.shape != (16, 13) or pixels.shape != gaps.shape or counts.shape != (13,)
            or (counts < 0).any() or (counts > 4800).any()):
        raise ValueError('sweep shape or counts')
    empty = counts == 0
    if (not np.isposinf(gaps[:, empty]).all() or not (pixels[:, empty] == -1).all()
            or not np.isfinite(gaps[:, ~empty]).all() or (gaps[:, ~empty] < -.20).any()
            or (pixels[:, ~empty] < 0).any() or (pixels[:, ~empty] >= 4800).any()):
        raise ValueError('invalid frame minimum')
    out = dict(valid_counts=counts.tolist())
    for key, array in [('gaps', gaps), ('pixels', pixels)]:
        values = array.astype(object)
        values[:, empty] = None
        out[key] = values.tolist()
    out['frame_sha256'] = [
        sha256(_json([counts[i].item(), [row[i] for row in out['gaps']],
                      [row[i] for row in out['pixels']]]).encode()).hexdigest()
        for i in range(13)]
    return out


def main():
    import torch

    start = perf_counter()
    files = sorted((Path(os.environ['PANEL'])/'rays').glob('*.npz'))
    if len(files) != 44*4:
        raise ValueError('expected exactly 176 sensor files')
    root = Path(os.environ['E4_OUT'])
    if torch.cuda.device_count() != 1:
        raise RuntimeError('expected one visible CUDA device')
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()
    device = torch.cuda.get_device_properties(0)
    timings, empty = [], 0
    with torch.inference_mode(), (root/'dense.jsonl').open('x') as handle:
        for i, path in enumerate(files):
            data, digest = _read(path)
            result, timing = _sweep(torch, data)
            row = dict(key=path.stem, sha256=digest, **_pack(result), **timing)
            empty += row['valid_counts'].count(0)
            timings.append(timing['kernel_ms'])
            if i == 0:
                reverse, repeat = _sweep(torch, data, reverse=True)
                same = all(a.tobytes() == b.tobytes() for a, b in zip(result, reverse))
                row['reverse'] = dict(**repeat, same=same, frame_sha256=_pack(reverse)['frame_sha256'])
            print(_json(row), file=handle, flush=True)
            if i == 0 and not same:
                raise ValueError('frame and candidate reversal mismatch')
    stats = dict(files=len(files), frames=13*len(files), empty_frames=empty,
                 proposals=16*len(files), reverse_key=files[0].stem, reverse_equal=same,
                 gpu=device.name, cuda=torch.version.cuda, torch=str(torch.__version__),
                 capability=[device.major, device.minor], device_bytes=device.total_memory,
                 allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                 kernel_ms=sum(timings), median_kernel_ms=float(np.median(timings)),
                 reverse_ms=repeat['kernel_ms'], seconds=perf_counter()-start, precision='float64',
                 dense_sha256=sha256((root/'dense.jsonl').read_bytes()).hexdigest(),
                 pixel_index='v*80+u within frame, lowest index on a tie',
                 frame_hash='compact JSON [valid_count,gaps_column,pixels_column]')
    with (root/'gpu.json').open('x') as handle:
        print(_json(stats), file=handle)


if __name__ == '__main__':
    main()
