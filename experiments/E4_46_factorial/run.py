"""Single-thread, offline E4.46 D01a runner. Use scripts/goal_run.sh with a 900 s limit."""
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

from experiments.E4_29_increment.run import SEEDS, SIDES, check, digest
from experiments.E4_30_decode.score import SHAPE, load_video, references
from .algebra import (ARMS, CHANNELS, COEF_ORDER, CONTROL, EPS, NATURAL, RAW_ORDER,
                      pixel_block, raw_errors)
from .metrics import score_layout, summarize
from .sources import PINS, check_states, inputs

BLOCK = 32768
RSS_LIMIT = 6 * 2**30
DISK_LIMIT = 64 * 2**20
SECONDS = 900


def peak_kib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def guard(start):
    check(time.monotonic() - start <= SECONDS and peak_kib() * 1024 <= RSS_LIMIT, 'CPU budget')
    check(len(list(Path('/proc/self/task').iterdir())) == 1, 'unexpected worker thread')


def preflight(out):
    check(sys.platform == 'linux' and sys.byteorder == 'little' and
          os.environ['CUDA_VISIBLE_DEVICES'] == '' and all(
              os.environ[k] == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
          'single-thread CPU required')
    check(out.is_dir() and not any(out.iterdir()) and
          0 < int((out.parent / 'timeout').read_text()) <= SECONDS, 'fresh bounded run')
    # Linux ignores RLIMIT_RSS. A stricter bound on address space also caps
    # private resident data and fails allocation before overcommitting memory.
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if soft == resource.RLIM_INFINITY or soft > RSS_LIMIT:
        resource.setrlimit(resource.RLIMIT_AS, (RSS_LIMIT, hard))


def frame_moments(frames):
    """24 decoded FP32 frames followed by four uint8 targets and one uint8 current."""
    check(len(frames) == 29 and frames[0].size > 0 and all(
        frame.shape == frames[0].shape and frame.dtype == (np.float32 if j < 24 else np.uint8)
        for j, frame in enumerate(frames)), 'frame shape or storage precision')
    flat = [f.reshape(-1) for f in frames]
    rgb, gram = np.zeros((29, 29)), np.zeros((29, 29))
    error = np.zeros(29)
    for first in range(0, flat[0].size, BLOCK):
        x = np.stack([f[first:first + BLOCK] for f in flat], dtype=np.float64)
        x[24:] /= 255
        a, b, e = pixel_block(x)
        rgb += a
        gram += b
        error = np.maximum(error, e)
    return rgb, gram, error


def layout(seed, entries, targets, panel, decoded, start):
    refs = [r for side in SIDES for r in references(panel, targets, seed, side)]
    current = refs[0][0]
    check(all(np.array_equal(r[0], current) for r in refs), 'unmatched current')
    videos = []
    origins = {}
    for w, side, n in (*NATURAL, *CONTROL):
        video = load_video(decoded, entries[seed, w, side, n])
        check(np.array_equal(origins.setdefault(w, video[0]), video[0]), 'decoded prefix drift')
        videos.append(video)
        guard(start)
    rgb, gram = np.zeros((29, 29)), np.zeros((29, 29))
    inverse = np.zeros(29)
    errors = {arm: [] for arm in ARMS}
    frames = list(range(1, SHAPE[0]))
    for f in frames:
        raw, transformed, error = frame_moments([r[f] for r in videos + refs] + [current])
        for arm in ARMS:
            errors[arm].append(raw_errors(raw, current.size, arm))
        rgb += raw
        gram += transformed
        inverse = np.maximum(inverse, error)
        guard(start)
    check(len(frames) * current.size == CHANNELS, 'future RGB count')
    return dict(seed=seed, channels=CHANNELS, frames=frames, max_inverse_error=inverse.tolist(),
                frame_mse={k: np.stack(v, axis=1).tolist() for k, v in errors.items()},
                rgb_gram=rgb.tolist(), coefficient_gram=gram.tolist())


def save(out, name, record):
    payload = (json.dumps(record, allow_nan=False) + '\n').encode()
    check(sum(p.stat().st_size for p in out.iterdir()) + len(payload) <= DISK_LIMIT,
          'incremental artifact budget')
    with (out / name).open('ab' if name.endswith('.jsonl') else 'xb') as f:
        f.write(payload)


def main():
    start = time.monotonic()
    out, decoded, panel, history, endpoint = [Path(os.environ[k]) for k in
                                              ('E4_OUT', 'DECODED', 'PANEL', 'E415', 'E418')]
    preflight(out)
    guard(start)
    entries, scores, previous, targets, queries, ends = inputs(out, decoded, panel, history, endpoint)
    rows = []
    for seed in SEEDS:
        print('checking', seed, flush=True)
        check_states(seed, history, endpoint, queries, ends)
        record = layout(seed, entries, targets, panel, decoded, start)
        save(out, 'grams.jsonl', record)
        row = score_layout(record, scores, previous)
        rows.append(row)
        save(out, 'layouts.jsonl', row)
        print('verified', seed, time.monotonic() - start, peak_kib(), flush=True)
    stats = summarize(rows)
    files = {k: digest((out / k).read_bytes()) for k in ('grams.jsonl', 'layouts.jsonl')}
    report = dict(sources=PINS, files=files, rgb_order=RAW_ORDER, coefficient_order=COEF_ORDER,
                  capture_pin=os.environ['CAPTURE_PIN'], channels=CHANNELS, epsilon=EPS, block=BLOCK,
                  layouts=len(rows), actual_noise_draws=24, natural_clips=192, roundtrip_clips=96,
                  current_comparisons=96, unique_current_images=12, reference_clips=48,
                  executed_actions=0, gpu_seconds=0, threads=1, numpy=np.__version__,
                  machine=platform.machine(), peak_kib=peak_kib(), seconds=time.monotonic() - start,
                  statistics=stats)
    guard(start)
    save(out, 'summary.json', report)
    guard(start)
    print(stats['gates'], flush=True)


if __name__ == '__main__':
    main()
