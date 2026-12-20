"""One CPU-only confirmation. All pose predictions are sealed before scoring."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import time

import cv2
import numpy as np

from experiments.E4_27_binding import bind
from experiments.E4_29_increment import run as ledger
from experiments.E4_35_pose import calibration as cal, pose, score
from wms import spatial
from . import score as confirmation


check, digest, write = ledger.check, ledger.digest, ledger.write
scene = bind.scene
ROOT = Path(__file__).resolve().parents[2]
DESIGN_PIN = 'f804017c3b60446c2b4ba9364f5aa98440277df9dc900fcd7a4201148fc3f8db'
DEVELOPMENT = '78357275c2695ac6094f0c0b06ce219eb42be478'
PINS = {
    pose: 'e46a2ca24f461ec4c52b96e79d069590d1b1c5b0e4f6776a7adffd6699ce6c7b',
    cal: 'f0893d5ec61bf8f3d038de4395bc00f246df68193f3a0ec4cfbfd5ef45b470c3',
    score: 'ce7e0fb6f8be111877ce6e3d1fb7abf0407d58afd08e59f3e5b32df3eaa0ee21',
    scene: 'a8b80267983c78511b79728a949af4f100d640703063b0e643b1e5d9a72ea674',
    scene.base: 'e316a47a98bf7f1de558bb7f9837020ac8c74e124a66e3e9f8b21d7567a1d6eb',
    bind: '5f62d0467754f7a3a058389b50df170ab780c604fcb72ee04220a6a75deb8abc',
    spatial: '4b15a7c2c1e224fc0122e27851e72b86d6e842cdfd416f12a1e95090121b30a4',
    ledger: 'e83f7a2f7dae370e37da4fa5a7f7e2dc9a8051f09961ce33828ecdfa44baafec',
}


def file_hash(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical(item):
    return json.dumps(item, allow_nan=False, separators=(',', ':'), sort_keys=True)


def sources():
    files = {}
    for module, pin in PINS.items():
        file = Path(module.__file__).resolve()
        check(file_hash(file) == pin, f'frozen source changed: {file.name}')
        files[str(file.relative_to(ROOT))] = pin
    check(file_hash(Path(__file__).with_name('design.md')) == DESIGN_PIN, 'protocol changed')
    check((scene.base.BODY.radius, scene.base.BODY.half, scene.base.WALL_WIDTH, scene.base.EPS)
          == (cal.RADIUS, cal.HALF, cal.WIDTH, score.EPS), 'body or wall drift')
    check(scene.SEEDS == score.SEEDS == tuple(range(41501, 41513))
          and confirmation.SEEDS == tuple(range(43501, 43561))
          and confirmation.TOTAL == 6120 and not set(scene.SEEDS).intersection(confirmation.SEEDS),
          'layout split changed')
    return files


def claim(root, stage):
    check(root.name == 'data' and root.parent.name.startswith('run_') and root.parent.parent == stage
          and root.is_dir() and not any(root.iterdir()), 'require new, empty confirmation output')
    with (stage / 'started.once').open('x') as marker:
        print(root.parent.name, datetime.now(timezone.utc).isoformat(), file=marker)


def inputs(seed):
    """Validate histories and command clips independently of the D01 test renderer."""
    past, future, history, depth = {}, {}, {}, {}
    for world in scene.WORLDS:
        video = scene.history(seed, world)
        check(video.shape == (13, 480, 832, 3) and video.dtype == np.uint8, 'history format')
        past[world] = digest(video.tobytes())
        observed = bind.frames(seed, world)[12]
        check(observed.tick == 12 and observed.valid.all() and observed.pose_ok
              and observed.meters_per_unit == 1. and observed.error_m == 0.
              and np.isfinite(observed.depth).all() and observed.depth.min() > 0.
              and np.array_equal(observed.camera_to_world, [[1, 0, 0, 0], [0, 0, -1, 0],
                                                            [0, 1, 0, 1], [0, 0, 0, 1]])
              and np.array_equal(observed.K, scene.base._rays(80, 60)[2]), 'sensor')
        history[world], depth[world] = video[12].copy(), observed.depth.copy()
        history[world].setflags(write=False)
        depth[world].setflags(write=False)
        check(np.array_equal(history[world], history['O']) and np.array_equal(video[0], history['O'])
              and np.array_equal(depth[world], depth['O']), 'historical origin mismatch')
    for side, sign in scene._SIGN.items():
        for group, world in zip(cal.COMMANDS, ('O', side[0].upper()), strict=True):
            video = scene.future(seed, world, side)
            check(video.shape == (17, 480, 832, 3) and video.dtype == np.uint8
                  and np.array_equal(video[0], history['O']) and np.array_equal(video[-1], history['O']),
                  'command boundary or format')
            future[sign, group] = video
    return past, future, history, depth


def measure(seed, start, output):
    past, future, history, depth = inputs(seed)
    room = scene.base._room(seed, 'O')
    rays, textures = scene.base._rays(832, 480)[:2], scene.base._textures(seed)
    references = {f'{g}_{s}': digest(v.tobytes()) for (s, g), v in future.items()}
    audit = dict(seed=seed, first=start, count=confirmation.PER_LAYOUT, past=past, future=references,
                 origin=digest(history['O'].tobytes()), sensor=digest(depth['O'].tobytes()), targets=[])
    compared = {key: [] for key in future}
    static = {}
    for i, case in enumerate(cal.cases(room, scene.positions), start):
        target = cal.render(room, case, rays, textures)
        if case.group in cal.COMMANDS:
            key = case.sign, case.group
            check(np.array_equal(target, future[key][case.tick]), f'command RGB at {i}')
            compared[key].append(case.tick)
        elif case.group == 'static_pair':
            static[case.sign] = target.copy()
        elif case.group == 'translated_pair':
            check(np.array_equal(target, static.pop(case.sign)), 'rigid-motion pair RGB')
        target.setflags(write=False)
        prior, sensor = history[case.history], depth[case.history]
        audit['targets'].append(digest(target.tobytes()))
        tick = time.monotonic()
        result = pose.estimate(prior, sensor, target)
        elapsed = time.monotonic() - tick
        prediction = dict(index=i, history=digest(prior.tobytes()), depth=digest(sensor.tobytes()),
                          target=digest(target.tobytes()), estimate=result, seconds=elapsed,
                          estimate_sha256=digest(canonical(result).encode()))
        print(canonical(prediction), file=output, flush=True)
    check(len(audit['targets']) == audit['count'] and not static and len(compared) == 4
          and all(ticks == list(range(17)) for ticks in compared.values()), 'incomplete layout')
    return audit


def verify_seal(root, seal):
    check(json.loads((root / 'seal.json').read_text()) == seal
          and file_hash(root / 'predictions.jsonl') == seal['predictions']
          and file_hash(root / 'inputs.jsonl') == seal['inputs'], 'sealed records changed')


def read_scores(root, seal):
    verify_seal(root, seal)
    rows, times = [], []
    with (root / 'inputs.jsonl').open() as inputs_log, (root / 'predictions.jsonl').open() as predictions:
        for seed, record in zip(confirmation.SEEDS, inputs_log, strict=True):
            audit = json.loads(record)
            check(audit['seed'] == seed and audit['first'] == len(rows)
                  and audit['count'] == len(audit['targets']) == confirmation.PER_LAYOUT, 'layout index')
            room = scene.base._room(seed, 'O')
            for case, target in zip(cal.cases(room, scene.positions), audit['targets'], strict=True):
                pred = json.loads(next(predictions))
                check(pred['index'] == len(rows) and pred['history'] == audit['origin']
                      and pred['depth'] == audit['sensor'] and pred['target'] == target
                      and pred['estimate_sha256'] == digest(canonical(pred['estimate']).encode()),
                      'measurement lineage')
                rows.append(score.score_frame(len(rows), seed, room, case, pred))
                times.append(pred['seconds'])
        check(len(rows) == seal['count'] == confirmation.TOTAL and not predictions.readline(),
              'prediction count')
    verify_seal(root, seal)
    return rows, times


def check_size(root):
    check(sum(p.stat().st_size for p in root.parent.iterdir() if p.is_file()) +
          sum(p.stat().st_size for p in root.iterdir()) <= 1 << 30, 'disk budget exceeded')


def main():
    import scipy

    started = time.monotonic()
    root = Path(os.environ['E4_OUT']).resolve()
    stage = (Path(os.environ['W']) / 'E4 v2' / 'outputs' / 'E4_39_confirmation').resolve()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    check(cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL() and os.environ['CUDA_VISIBLE_DEVICES'] == ''
          and all(os.environ[key] == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
          'require one CPU thread and no GPU')
    check((np.__version__, cv2.__version__, scipy.__version__) == ('1.26.4', '4.11.0', '1.15.3'),
          'E4.35 numerical runtime changed')
    pins = sources()
    claim(root, stage)
    path, index = root / 'predictions.jsonl', root / 'inputs.jsonl'
    with path.open('x') as output, index.open('x') as inputs_log:
        for pos, seed in enumerate(confirmation.SEEDS):
            audit = measure(seed, pos * confirmation.PER_LAYOUT, output)
            print(canonical(audit), file=inputs_log, flush=True)
            check_size(root)
            print('measured', seed, audit['count'], flush=True)
    seal = dict(development=DEVELOPMENT, sources=pins, design=DESIGN_PIN, predictions=file_hash(path),
                inputs=file_hash(index), count=confirmation.TOTAL, numpy=np.__version__,
                opencv=cv2.__version__, scipy=scipy.__version__)
    write(root, 'seal.json', seal)
    print('sealed', seal['predictions'], flush=True)
    rows, times = read_scores(root, seal)
    write(root, 'scores.jsonl', rows)
    report = confirmation.summarize(rows)
    check(sources() == pins, 'source integrity')
    report.update(seal=seal, scores_sha256=file_hash(root / 'scores.jsonl'), seconds=time.monotonic()-started,
                  estimate_seconds=dict(n=len(times), total=sum(times), median=float(np.median(times)),
                                        p95=float(np.percentile(times, 95))),
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(root, 'summary.json', report)
    with (root / 'public.sha256').open('x') as manifest:
        for name in ('inputs.jsonl', 'seal.json', 'scores.jsonl', 'summary.json'):
            print(file_hash(root / name), ' ', name, sep='', file=manifest)
    check_size(root)
    print('completed', report['total'], 'passed', report['passed'], flush=True)


if __name__ == '__main__':
    main()
