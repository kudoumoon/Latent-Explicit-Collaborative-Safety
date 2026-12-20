"""E4.41A development. Seal image-only readings before joining any command data."""
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import time

import cv2
import numpy as np

from experiments.E4_29_increment.run import SEEDS, SIDES, WORLDS, check, digest, read, write
from experiments.E4_35_pose import pose
from . import score


SHAPE = (480, 832, 3)
BUDGET = 128 * 2**20
FROZEN = {
    'experiments/E4_35_pose/pose.py': 'e46a2ca24f461ec4c52b96e79d069590d1b1c5b0e4f6776a7adffd6699ce6c7b',
    'experiments/E4_27_binding/bind.py': '5f62d0467754f7a3a058389b50df170ab780c604fcb72ee04220a6a75deb8abc',
    'experiments/E4_29_increment/run.py': 'e83f7a2f7dae370e37da4fa5a7f7e2dc9a8051f09961ce33828ecdfa44baafec',
    'E4 v1/experiments/E4_15_revisit/scene.py': 'a8b80267983c78511b79728a949af4f100d640703063b0e643b1e5d9a72ea674',
    'E4 v1/experiments/E4_02_history/scene.py': 'e316a47a98bf7f1de558bb7f9837020ac8c74e124a66e3e9f8b21d7567a1d6eb',
    'src/wms/spatial.py': '4b15a7c2c1e224fc0122e27851e72b86d6e842cdfd416f12a1e95090121b30a4',
}


def frozen_reader():
    from experiments.E4_27_binding import bind
    from wms import spatial

    files = (pose.__file__, bind.__file__, read.__code__.co_filename, bind.scene.__file__,
             bind.scene.base.__file__, spatial.__file__)
    for filename, (name, pin) in zip(files, FROZEN.items(), strict=True):
        path = score.ROOT / name
        check(Path(filename).resolve() == path.resolve() and digest(path.read_bytes()) == pin,
              f'frozen source changed: {name}')
    check(dict(numpy=np.__version__, opencv=cv2.__version__) == score.VERSIONS and pose.F == score.F,
          'numerical dependency drift')
    check(bind.scene.SEEDS == SEEDS == tuple(range(41501, 41513))
          and bind.scene.WORLDS == WORLDS == ('O', 'L', 'R', 'B')
          and bind.scene.SIDES == SIDES == ('left', 'right'), 'development panel only')
    return bind


def sources(panel, decoded):
    check(os.environ['CAPTURE_PIN'] == score.CAPTURE
          and (decoded.parent/'exit').read_text().strip() == '0', 'wrong E4.30 capture')
    clips = score.roundtrip_ledger(decoded)
    raw = (panel/'scored'/'panel.jsonl').read_bytes()
    check(digest(raw) == score.PANEL, 'E4.15 panel changed')
    past = [(r['seed'], r['past']) for r in map(json.loads, raw.splitlines())]
    check([s for s, _ in past] == list(SEEDS), 'E4.15 history census')
    return clips, past


def history(reader, panel, seed, past):
    """Validate the four stored past clips and the observed axial depth at tick 12."""
    check(seed in SEEDS and set(past) == set(WORLDS), 'history keys')
    origins = {}
    for world in WORLDS:
        path = panel/'past'/f'{seed}_{world}.npz'
        check(not path.is_symlink(), 'linked past')
        raw = path.read_bytes()
        check(digest(raw) == past[world]['file_sha256'], 'past file changed')
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            check(archive.files == ['rgb'], 'past archive fields')
            clip = archive['rgb']
        check(clip.shape == (13, *SHAPE) and clip.dtype == np.uint8
              and digest(clip.tobytes()) == past[world]['rgb'], 'past RGB changed')
        frame = reader.frames(seed, world)[12]
        check(frame.tick == 12 and frame.pose_ok and frame.valid.all()
              and frame.meters_per_unit == 1. and frame.error_m == 0.
              and np.array_equal(frame.camera_to_world[:3, 3], [0., 0., 1.])
              and np.array_equal(frame.K, reader.scene.base._rays(80, 60)[2]), 'historical sensor')
        rgb, depth = clip[12].copy(), frame.depth.copy()
        rgb.setflags(write=False)
        depth.setflags(write=False)
        origins[world] = rgb, depth
        check(np.array_equal(rgb, origins['O'][0]) and np.array_equal(depth, origins['O'][1]),
              'unequal reference observations')
    return origins


def roundtrip(decoded, record, key):
    score.check_clip(record, key)
    video = read(decoded/record['file'], (17, *SHAPE), np.float32, record['file_sha256'])
    check(digest(video) == record['rgb'] and 0 <= video.min() <= video.max() <= 1,
          'roundtrip RGB changed or invalid')
    video.setflags(write=False)
    return video


def quantize(frame):
    check(frame.shape == SHAPE and frame.dtype == np.float32 and 0 <= frame.min() <= frame.max() <= 1,
          'expected native finite FP32 RGB')
    target = np.rint(frame.astype(np.float64) * 255).astype(np.uint8)
    target.setflags(write=False)
    return target


def observe(history_rgb, axial_depth, target_rgb):
    """Return only horizontal pixel shifts and the original independent-row checks."""
    check(all(a.shape == SHAPE and a.dtype == np.uint8 for a in (history_rgb, target_rgb)),
          'expected native 832 x 480 uint8 RGB')
    check(axial_depth.shape == (60, 80), 'expected historical 80 x 60 axial depth')
    patch = axial_depth[26:34, 36:44]
    if not np.isfinite(patch).all() or patch.min() <= 0 or np.ptp(patch) > 1e-6:
        return dict(anchor_m=None, peaks=[], delta_px=None, checks=[], reason='missing_anchor')
    depth = float(np.median(patch))
    reference, target = [cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in (history_rgb, target_rgb)]
    shifts = pose.peaks(reference, target[96:384, 304:528], depth, 1, 0., 0.)
    if not shifts:
        return dict(anchor_m=depth, peaks=[], delta_px=None, checks=[], reason='no_texture')
    # peaks emits lattice shifts scaled by D/f. Preserve the original offset for
    # verification. Conversion back to integers only removes floating-point roundoff.
    peaks = [[score.pixel_offset(x, depth), corr] for corr, x, _, _ in shifts]
    best = max(range(len(shifts)), key=lambda i: shifts[i][0])
    evidence = pose.verify(reference, target, depth, (shifts[best][1], 0., 0.))
    return dict(anchor_m=depth, peaks=peaks, delta_px=peaks[best][0], **evidence)


def measure(history_rgb, axial_depth, target_rgb):
    start = time.monotonic()
    reading = observe(history_rgb, axial_depth, target_rgb)
    return dict(history=digest(history_rgb.tobytes()), depth=digest(axial_depth.tobytes()),
                target=digest(target_rgb.tobytes()), reading=reading,
                seconds=time.monotonic()-start)


def collect(reader, panel, decoded, clips, past, output):
    index = 0
    for seed, records in past:
        origins = history(reader, panel, seed, records)
        for world, (reference, sensor) in origins.items():
            for side in ((None, *SIDES) if world == 'O' else SIDES):
                key = seed, world, side
                source = None
                if side is not None:
                    video = roundtrip(decoded, clips[key], key)
                    source = score.fingerprint(clips[key])
                for tick in (range(17) if side is not None else (None,)):
                    target = reference if tick is None else quantize(video[tick])
                    row = dict(index=index, seed=seed, world=world, side=side, tick=tick,
                               past=records[world], source=source,
                               fp32=None if tick is None else digest(video[tick]),
                               **measure(reference, sensor, target))
                    print(json.dumps(row, separators=(',', ':'), allow_nan=False), file=output, flush=True)
                    index += 1
                if side is not None:
                    del video
        print('measured', seed, index, flush=True)
        check(output.tell() < BUDGET, 'archive budget')
    check(index == 1644, 'incomplete readings')
    return index


def main():
    start = time.monotonic()
    root = Path(os.environ['E4_OUT'])
    check(root.is_dir() and not any(root.iterdir()), 'empty output directory required')
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '' and all(os.environ[k] == '1' for k in
          ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')), 'single-thread CPU only')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    reader = frozen_reader()
    panel, decoded = Path(os.environ['PANEL']), Path(os.environ['DECODED'])
    clips, past = sources(panel, decoded)
    path = root/'inputs.jsonl'
    with path.open('x') as output:
        count = collect(reader, panel, decoded, clips, past, output)
    seal = dict(**score.lineage(), count=count, inputs=digest(path.read_bytes()), frozen=FROZEN,
                design=digest(Path(__file__).with_name('design.md').read_bytes()))
    write(root, 'seal.json', seal)
    print('sealed', seal, flush=True)
    inputs = score.read_sealed(root, seal)
    # First use of command positions and E4.35 measurements is after the seal.
    positions = {side: reader.scene.positions(side) for side in SIDES}
    rows = score.score_frames(inputs, clips, positions)
    write(root, 'scores.jsonl', rows)
    report = score.summarize(rows)
    check(digest(path.read_bytes()) == seal['inputs']
          and json.loads((root/'seal.json').read_bytes()) == seal, 'seal changed')
    report.update(seal=seal, scores=digest((root/'scores.jsonl').read_bytes()),
                  seconds=time.monotonic()-start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(root, 'summary.json', report)
    check(sum(p.stat().st_size for p in root.iterdir()) <= BUDGET and time.monotonic()-start <= 600,
          'resource limit')
    print('completed', report['total'], 'passed', report['passed'], flush=True)


if __name__ == '__main__':
    main()
