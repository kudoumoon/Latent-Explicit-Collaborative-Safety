"""Generate separated historical and evaluation-only clips."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_02_history.analyze import check, digest
from . import scene


def archive(path, rgb, frames):
    check(rgb.dtype == np.uint8 and rgb.shape == (frames, 480, 832, 3), 'video')
    with path.open('xb') as f:
        np.savez(f, rgb=rgb)
    with np.load(path, allow_pickle=False) as data:
        check(np.array_equal(data['rgb'], rgb), 'roundtrip')
    return dict(rgb=digest(rgb.tobytes()), file_sha256=digest(path.read_bytes()))


def changed(video, baseline, side):
    mask = (video != baseline).any(-1)
    check(not mask[0].any() and not mask[-1].any(), 'endpoint')
    check(not (mask[:, :, 416:] if side == 'left' else mask[:, :, :416]).any(), 'side')
    return mask.sum((1, 2)).tolist()


def layout(seed, root):
    info = scene.geometry(seed)
    past = {w: scene.history(seed, w) for w in scene.WORLDS}
    current = past['O'][0]
    check(all(np.array_equal(x[0], current) and np.array_equal(x[-1], current)
              for x in past.values()), 'history boundary')
    row = dict(seed=seed, geometry=info, past={}, future={})
    for world, clip in past.items():
        row['past'][world] = archive(root/'past'/f'{seed}_{world}.npz', clip, 13)
    for side, wall, other in [('left', 'L', 'R'), ('right', 'R', 'L')]:
        area = changed(past[wall], past['O'], side)
        check(area[4] and area[8] and area == changed(past['B'], past[other], side), 'history')
        row['past'][wall]['changed'] = area
        references = {}
        for bit, w, opposite in [(0, 'O', other), (1, wall, 'B')]:
            video = scene.future(seed, w, side)
            check(np.array_equal(video[0], current) and np.array_equal(video[-1], current)
                  and np.array_equal(video, scene.future(seed, opposite, side)), 'wrong reference')
            references[bit] = video
            row['future'].setdefault(side, {})[str(bit)] = archive(
                root/'future'/f'{seed}_{side}_{bit}.npz', video, 17)
        area = changed(references[1], references[0], side)
        check(area[8] > 0, 'missing reference wall')
        row['future'][side]['1']['changed'] = area
    return row


def run(root):
    (root/'past').mkdir()
    (root/'future').mkdir()
    (root/'scored').mkdir()
    with (root/'scored'/'panel.jsonl').open('x') as handle:
        for seed in scene.SEEDS:
            print(json.dumps(layout(seed, root), allow_nan=False), file=handle, flush=True)
            print('completed', seed, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
