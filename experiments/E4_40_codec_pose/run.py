"""E4.40 D01, archived without execution. E4.39 did not meet its release gate.

The original measurement and scoring pipeline is preserved for inspection.
This version cannot be launched, including through scripts/goal_run.sh.
"""
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from experiments.E4_29_increment.run import SEEDS, SIDES, WORLDS, check, digest, write
from experiments.E4_30_decode.score import load_capture, load_video
from experiments.E4_35_pose import pose
from . import score


DEVELOPMENT = '78357275c2695ac6094f0c0b06ce219eb42be478'
CAPTURE = '20d8a6fe661f2a8ae08ef00e3f91eb42cb2bfb254af14e713d50a3242eab556d'
ROUNDTRIP = '1c812be63f302336d405dcd766ab193197cd6955e330941d6373e6fc082e2902'
PANEL = '6f1fb58a867d0d452c73375c18a2b2d4356110026f63047c0a8c1d820bd98d26'
FROZEN = {
    'experiments/E4_35_pose/pose.py': 'e46a2ca24f461ec4c52b96e79d069590d1b1c5b0e4f6776a7adffd6699ce6c7b',
    'experiments/E4_35_pose/run.py': '18bb81dd99be5db73594a41ff3f1220584e51eddc6d12ab083e07ef2c37409e7',
    'experiments/E4_27_binding/bind.py': '5f62d0467754f7a3a058389b50df170ab780c604fcb72ee04220a6a75deb8abc',
    'experiments/E4_29_increment/run.py': 'e83f7a2f7dae370e37da4fa5a7f7e2dc9a8051f09961ce33828ecdfa44baafec',
    'experiments/E4_30_decode/score.py': '858c5ff0f67960e9bca05619e4342d20511f2b886fbc10e5f49eb104f343ec3c',
    'E4 v1/experiments/E4_15_revisit/scene.py': 'a8b80267983c78511b79728a949af4f100d640703063b0e643b1e5d9a72ea674',
    'E4 v1/experiments/E4_02_history/scene.py': 'e316a47a98bf7f1de558bb7f9837020ac8c74e124a66e3e9f8b21d7567a1d6eb',
    'src/wms/spatial.py': '4b15a7c2c1e224fc0122e27851e72b86d6e842cdfd416f12a1e95090121b30a4',
}
VERSIONS = dict(numpy='1.26.4', scipy='1.15.3', opencv='4.11.0')


def require_release():
    """D01 is closed. No environment variable or launch argument grants release."""
    raise SystemExit('E4.40 D01 was never run. E4.39 did not meet the prerequisite. '
                     'This archived implementation is disabled.')


def frozen_reader():
    # scipy and the legacy E4 v1 import path are required only for data collection.
    import scipy
    from experiments.E4_35_pose import run as reader
    from wms import spatial

    base = Path(__file__).resolve().parents[2]
    sources = (pose.__file__, reader.__file__, reader.frames.__code__.co_filename,
               check.__code__.co_filename, load_video.__code__.co_filename, reader.scene.__file__,
               reader.scene.base.__file__, spatial.__file__)
    for filename, (rel, pin) in zip(sources, FROZEN.items(), strict=True):
        check(Path(filename).resolve() == (base/rel).resolve() and digest((base/rel).read_bytes()) == pin,
              f'frozen source changed: {rel}')
    check(dict(numpy=np.__version__, opencv=cv2.__version__, scipy=scipy.__version__) == VERSIONS,
          'E4.35 numerical dependency drift')
    check(reader.scene.SEEDS == SEEDS == tuple(range(41501, 41513))
          and reader.scene.WORLDS == WORLDS == ('O', 'L', 'R', 'B')
          and reader.scene.SIDES == SIDES == ('left', 'right') and reader.PIN == PANEL,
          'expected E4.35 development panel')
    return reader


def load_sources(panel, decoded):
    require_release()
    check(os.environ['CAPTURE_PIN'] == CAPTURE, 'wrong E4.30 capture')
    # load_capture validates both manifests and the order of seals. Pixel access
    # is separately restricted to the 96 exact round-trip keys and filenames.
    entries, pins = load_capture(decoded)
    check(pins['roundtrip'] == ROUNDTRIP, 'roundtrip ledger')
    clips = {}
    for seed in SEEDS:
        for world in WORLDS:
            for side in SIDES:
                key = seed, world, side, None
                clips[key] = entries[key]
    raw = (panel/'scored'/'panel.jsonl').read_bytes()
    check(digest(raw) == PANEL, 'E4.15 panel')
    # Retain just the past file fingerprints, never load any future references.
    past = [(p['seed'], p['past']) for p in map(json.loads, raw.splitlines())]
    check([seed for seed, _ in past] == list(SEEDS), 'E4.15 layout order')
    return clips, past


def history(reader, panel, seed, past):
    """Same RGB and sensor checks as E4.35, without its future-clip loader."""
    check(seed in SEEDS and set(past) == set(WORLDS), 'development history census')
    origins = {}
    for world in WORLDS:
        clip = reader.clip(panel/'past'/f'{seed}_{world}.npz', 13, past[world])
        observed = reader.frames(seed, world)[12]
        check(observed.tick == 12 and observed.pose_ok and observed.valid.all()
              and observed.meters_per_unit == 1. and observed.error_m == 0.
              and np.array_equal(observed.camera_to_world[:3, 3], [0., 0., 1.])
              and np.array_equal(observed.K, reader.scene.base._rays(80, 60)[2])
              and np.isfinite(observed.depth).all(), 'historical sensor')
        rgb, sensor = clip[12].copy(), observed.depth.copy()
        rgb.setflags(write=False)
        sensor.setflags(write=False)
        origins[world] = rgb, sensor
        check(np.array_equal(rgb, origins['O'][0]) and np.array_equal(sensor, origins['O'][1]),
              'unequal historical origins')
    return origins


def roundtrip(decoded, row, seed, world, side):
    check(seed in SEEDS and world in WORLDS and side in SIDES and row['stage'] == 'roundtrip'
          and row['n'] is None and row['dtype'] == 'torch.float16'
          and (row['seed'], row['world'], row['side']) == (seed, world, side)
          and row['file'] == f'roundtrip_{seed}_{world}_{side}_None.npy', 'not a matched roundtrip')
    video = load_video(decoded, row)  # file hash, shape, dtype, contiguous RGB hash and [0,1].
    video.setflags(write=False)
    return video


def quantize(frame):
    check(frame.dtype == np.float32 and frame.shape == (480, 832, 3)
          and 0 <= frame.min() <= frame.max() <= 1, 'expected native finite FP32 RGB')
    target = np.rint(frame.astype(np.float64) * 255).astype(np.uint8)
    target.setflags(write=False)
    return target


def measure(history_rgb, axial_depth, target_rgb):
    """Stateless single-frame measurement, with no command or scene arguments."""
    t = time.monotonic()
    result = pose.estimate(history_rgb, axial_depth, target_rgb)
    return dict(history=digest(history_rgb.tobytes()), depth=digest(axial_depth.tobytes()),
                target=digest(target_rgb.tobytes()), estimate=result,
                estimate_sha256=digest(canonical(result).encode()), seconds=time.monotonic()-t)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def public(pred):
    """Keep the full trace private, bind every public reading to it before scoring."""
    result = pred['estimate']
    check(pred['estimate_sha256'] == digest(canonical(result).encode()), 'estimate hash')
    row = {k: v for k, v in pred.items() if k != 'estimate'}
    row['anchor_m'] = result['depth']
    for name in score.METRIC:
        entry = result['baseline' if name == 'raw' else name]
        value = entry['raw' if name == 'raw' else 'pose']
        row[name] = dict(estimate=value, reason=entry['reason'] if value is None else None)
    return row


def collect(reader, panel, decoded, clips, past, private, inputs):
    require_release()
    count = 0
    for seed, records in past:
        origins = history(reader, panel, seed, records)
        for world in WORLDS:
            reference, sensor = origins[world]
            for side in ((None, *SIDES) if world == 'O' else SIDES):
                if side is None:
                    ticks, source = (None,), None
                else:
                    row = clips[seed, world, side, None]
                    video = roundtrip(decoded, row, seed, world, side)
                    ticks = range(17)
                    source = {k: row[k] for k in ('file', 'file_sha256', 'rgb')}
                for tick in ticks:
                    target = reference if tick is None else quantize(video[tick])
                    raw_hash = None if tick is None else digest(video[tick])
                    result = measure(reference, sensor, target)
                    pred = dict(index=count, seed=seed, world=world, side=side, tick=tick,
                                past=records[world], source=source, fp32=raw_hash, **result)
                    print(canonical(pred), file=private, flush=True)
                    print(canonical(public(pred)), file=inputs, flush=True)
                    count += 1
                if side is not None:
                    del video
        print('measured', seed, count, flush=True)
    check(count == 1644, 'incomplete collection')
    return count


def verify_seal(root, seal, file_hash):
    check(json.loads((root/'seal.json').read_bytes()) == seal and seal['count'] == 1644
          and file_hash(root/'predictions.jsonl') == seal['predictions']
          and file_hash(root/'inputs.jsonl') == seal['inputs'], 'seal mismatch')


def read_sealed(root, seal, file_hash):
    verify_seal(root, seal, file_hash)
    rows = []
    with (root/'predictions.jsonl').open() as full, (root/'inputs.jsonl').open() as index:
        for pred, item in zip(full, index, strict=True):
            row = json.loads(item)
            check(public(json.loads(pred)) == row, 'private and public records differ')
            rows.append(row)
    score.check_order(rows)
    return rows


def main():
    require_release()
    start = time.monotonic()
    root = Path(os.environ['E4_OUT'])
    check(root.is_dir() and not any(root.iterdir()), 'empty output directory required')
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '' and all(os.environ[k] == '1' for k in
          ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')), 'single-thread CPU only')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    reader = frozen_reader()
    panel, decoded = Path(os.environ['PANEL']), Path(os.environ['DECODED'])
    clips, past = load_sources(panel, decoded)
    path, index = root/'predictions.jsonl', root/'inputs.jsonl'
    with path.open('x') as private, index.open('x') as inputs:
        count = collect(reader, panel, decoded, clips, past, private, inputs)
    seal = dict(development=DEVELOPMENT, frozen=FROZEN, versions=VERSIONS, panel=PANEL,
                capture=CAPTURE, roundtrip=ROUNDTRIP, count=count, scores35=score.SCORES35,
                predictions=reader.file_hash(path), inputs=reader.file_hash(index))
    write(root, 'seal.json', seal)
    print('sealed', seal, flush=True)
    readings = read_sealed(root, seal, reader.file_hash)
    # This is the first access to the commands and calibration scores.
    positions = {s: reader.scene.positions(s) for s in SIDES}
    rows = score.score_frames(readings, positions)
    write(root, 'scores.jsonl', rows)
    report = score.summarize(rows)
    verify_seal(root, seal, reader.file_hash)
    report.update(seal=seal, scores=reader.file_hash(root/'scores.jsonl'), seconds=time.monotonic()-start)
    write(root, 'summary.json', report)
    check(all(p.stat().st_size < 25_000_000 for p in root.iterdir() if p != path)
          and sum(p.stat().st_size for p in root.iterdir()) < 512*2**20, 'archive size')
    print('completed', report['total'], 'passed', report['passed'], flush=True)


if __name__ == '__main__':
    main()
