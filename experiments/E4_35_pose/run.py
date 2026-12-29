"""E4.35 development only. Validate full archived clips, measure, seal, score."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import scipy

from experiments.E4_27_binding.bind import frames, scene
from experiments.E4_29_increment.run import check, digest, write
from . import calibration, pose, score


PIN = '6f1fb58a867d0d452c73375c18a2b2d4356110026f63047c0a8c1d820bd98d26'


def clip(path, count, record):
    check(not path.is_symlink(), 'linked input')
    raw = path.read_bytes()
    check(digest(raw) == record['file_sha256'], str(path))
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        check(archive.files == ['rgb'], 'archive fields')
        video = archive['rgb']
    check(video.dtype == np.uint8 and video.shape == (count, 480, 832, 3)
          and digest(video.tobytes()) == record['rgb'], 'full clip RGB')
    video.setflags(write=False)
    return video


def inputs(folder, seed, panel):
    """Read values only after checking the file and whole-clip digest."""
    check(seed in score.SEEDS and panel['seed'] == seed
          and panel['geometry'] == scene.geometry(seed), 'development room')
    check(set(panel['past']) == set(scene.WORLDS) and set(panel['future']) == set(scene.SIDES),
          'archive census')
    history, depth, future = {}, {}, {}
    for world in scene.WORLDS:
        past = clip(folder/'past'/f'{seed}_{world}.npz', 13, panel['past'][world])
        observed = frames(seed, world)[12]
        check(observed.tick == 12 and observed.pose_ok and observed.valid.all()
              and observed.meters_per_unit == 1. and observed.error_m == 0.
              and np.array_equal(observed.camera_to_world[:3, 3], [0., 0., 1.])
              and np.array_equal(observed.K, scene.base._rays(80, 60)[2]), 'sensor')
        history[world] = past[12].copy()
        depth[world] = observed.depth.copy()
        history[world].setflags(write=False)
        depth[world].setflags(write=False)
        check(np.array_equal(history[world], history['O']) and np.array_equal(depth[world], depth['O']),
              'unequal current observations')
    for side in scene.SIDES:
        check(set(panel['future'][side]) == {'0', '1'}, 'direction census')
        for bit in (0, 1):
            key = (scene._SIGN[side], calibration.COMMANDS[bit])
            future[key] = clip(folder/'future'/f'{seed}_{side}_{bit}.npz', 17,
                               panel['future'][side][str(bit)])
            check(np.array_equal(future[key][0], history['O']), 'historical boundary')
    return history, depth, future


def canonical(record):
    return json.dumps(record, separators=(',', ':'), sort_keys=True, allow_nan=False)


def measure(folder, panel, start, output):
    seed = panel['seed']
    history, depth, future = inputs(folder, seed, panel)
    room = scene.base._room(seed, 'O')
    rays = scene.base._rays(832, 480)[:2]
    textures = scene.base._textures(seed)
    cases = list(calibration.cases(room, scene.positions))
    check(len(cases) == 102, 'layout size')
    static = {}
    compared = {key: [] for key in future}
    for i, case in enumerate(cases, start):
        target = calibration.render(room, case, rays, textures)
        if case.group in calibration.COMMANDS:
            key = case.sign, case.group
            check(np.array_equal(target, future[key][case.tick]), f'render or archive mismatch at {i}')
            compared[key].append(case.tick)
        elif case.group == 'static_pair':
            static[case.sign] = target.copy()
        elif case.group == 'translated_pair':
            check(np.array_equal(target, static.pop(case.sign)), 'rigid-motion pair RGB')
        target.setflags(write=False)
        prior = history[case.history]
        sensor = depth[case.history]
        tick = time.monotonic()
        # Deliberately call the same stateless estimator on every image, even twins.
        result = pose.estimate(prior, sensor, target)
        item = dict(index=i, history=digest(prior.tobytes()), depth=digest(sensor.tobytes()),
                    target=digest(target.tobytes()), estimate=result,
                    estimate_sha256=digest(canonical(result).encode()),
                    seconds=time.monotonic()-tick)
        print(canonical(item), file=output, flush=True)
    check(not static and all(ticks == list(range(17)) for ticks in compared.values()), 'audit count')
    return dict(seed=seed, first=start, count=len(cases), command_frames=68, past=panel['past'],
                future=panel['future'], origin=digest(history['O'].tobytes()),
                sensor=digest(depth['O'].tobytes()), twins=2)


def read_scores(path, audits):
    index = 0
    with path.open() as predictions:
        for seed, audit in zip(score.SEEDS, audits, strict=True):
            check(audit['seed'] == seed and audit['first'] == index, 'sealed index')
            room = scene.base._room(seed, 'O')
            for case in calibration.cases(room, scene.positions):
                pred = json.loads(next(predictions))
                check(pred['index'] == index and pred['history'] == audit['origin']
                      and pred['depth'] == audit['sensor']
                      and pred['estimate_sha256'] == digest(canonical(pred['estimate']).encode()),
                      'measurement lineage')
                yield score.score_frame(index, seed, room, case, pred)
                index += 1
        check(index == 1224 and not predictions.readline(), 'prediction count')


def file_hash(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    start = time.monotonic()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    root, folder = Path(os.environ['E4_OUT']), Path(os.environ['PANEL'])
    check(root.is_dir() and not any(root.iterdir()), 'empty output required')
    check(scene.SEEDS == score.SEEDS == tuple(range(41501, 41513)) and
          scene.WORLDS == ('O', 'L', 'R', 'B') and scene.SIDES == ('left', 'right'),
          'development only')
    check((scene.base.BODY.radius, scene.base.BODY.half, scene.base.WALL_WIDTH, scene.base.EPS)
          == (calibration.RADIUS, calibration.HALF, calibration.WIDTH, score.EPS), 'body or wall drift')
    raw = (folder/'scored'/'panel.jsonl').read_bytes()
    check(digest(raw) == PIN, 'panel changed')
    panels = [json.loads(line) for line in raw.splitlines()]
    check(tuple(p['seed'] for p in panels) == score.SEEDS, 'development layouts')
    path = root/'predictions.jsonl'
    index_path = root/'inputs.jsonl'
    with path.open('x') as output, index_path.open('x') as inputs_log:
        for pos, panel in enumerate(panels):
            audit = measure(folder, panel, pos * 102, output)
            print(canonical(audit), file=inputs_log, flush=True)
            print('measured', audit['seed'], audit['count'], flush=True)
    seal = dict(panel=PIN, predictions=file_hash(path), inputs=file_hash(index_path), count=1224,
                numpy=np.__version__, opencv=cv2.__version__, scipy=scipy.__version__)
    write(root, 'seal.json', seal)
    print('sealed', seal['predictions'], flush=True)
    audits = [json.loads(line) for line in index_path.read_bytes().splitlines()]
    rows = list(read_scores(path, audits))
    write(root, 'scores.jsonl', rows)
    report = score.summarize(rows)
    check(file_hash(path) == seal['predictions'] and file_hash(index_path) == seal['inputs'],
          'sealed records changed')
    report.update(seal=seal, seconds=time.monotonic()-start)
    write(root, 'summary.json', report)
    print('completed', report['total'], 'passed', report['passed'], flush=True)


if __name__ == '__main__':
    main()
