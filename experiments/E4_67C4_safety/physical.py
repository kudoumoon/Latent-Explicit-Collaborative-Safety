"""Cache both possible equal-cost physical queries before reading any change scores."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C4_safety.fixtures import path, check, sha, LENGTHS
from experiments.E4_67C4_safety.change import SCENES, PANEL
from experiments.E4_59_recheck.physical import replay, K
from wms.directed import DirectedMemory
from wms.spatial import Observation


def recent(depth, poses):
    memory = DirectedMemory('pose')
    for i in range(7, 13):
        if i > 7:
            memory.commit(str(i-7), poses[i-1:i+1, :3, 3])
            u = poses[i, :3, 3]-poses[i-1, :3, 3]
        else:
            u = -poses[i, :3, 2]
        # Original replay uses frame units for seconds.
        obs = Observation(i-7, float(i), depth[i], np.ones_like(depth[i], bool), K,
                          poses[i], 1., 0., 'analytic-z-59', True)
        memory.update(obs, u/np.linalg.norm(u))
    state = memory.snapshot()
    check(not state.reason and state.tick == 5 and state.seconds == 12., 'suffix')
    return state


def queries(state, axes):
    return [[state.query(f'{s}-{l}', path(axis, l)) for l in LENGTHS]
            for s, axis in enumerate(axes)]


def main(out, pack):
    check(sha(pack/'index.json') == SCENES and sha(pack/'truth.json') == PANEL, 'panel')
    entries = json.loads((pack/'index.json').read_bytes())
    result, cached = [], {}
    for record in json.loads((pack/'truth.json').read_bytes()):
        i = record['i']
        if i != len(result):
            check(i == len(result)-1 and not result[i]['seen'], 'alias')
            continue
        obs, cam = pack/f'{i:03d}.npz', pack/'numeric'/f'{i:03d}.npz'
        check(sha(obs) == record['obs'] and sha(cam) == entries[i]['file'], 'measurement')
        with np.load(cam) as f:
            pose = f['camera_cv']
        poses = pose @ np.diag([1., -1., -1., 1.])
        seen = np.array_equal(poses[4], poses[8])
        with np.load(obs) as f:
            depth, axes = f['dep'], f['axes']
        key = (depth.tobytes(), poses.tobytes(), axes.tobytes())
        if key not in cached:
            full, _ = replay(depth, poses)
            row = dict(seen=seen, full=queries(full, axes),
                       recent=queries(recent(depth, poses), axes) if seen else None)
            cached[key] = row
        result.append(cached[key])
        print(i, len(cached), flush=True)
    check(len(result) == 108, 'queries')
    (out/'index.json').write_text(json.dumps(dict(queries=result, unique=len(cached)), allow_nan=False))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
