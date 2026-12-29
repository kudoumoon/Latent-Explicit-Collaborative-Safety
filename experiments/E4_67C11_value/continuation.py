"""B8. Separate historical interpolation from a later depth measurement."""
from pathlib import Path
import sys
import numpy as np
from wms.safemove import require
from .intake import digest, dump
from .pair_run import ledger, observation
from .pair_score import check, data
from .interpolate import _calibration, _measure, ANCHORS
from .interpolation_score import direction

B7 = 'e4a6364c696a242746c1989da754c0e274b8d8b039412f6f06beec66c1d4e114'


def later(d, obs):
    k, pose, time = _calibration(*(obs[key] for key in ('K_rgb', 'camera_cv', 't_s')))
    tick = d['tick'][:, :7]
    future = tick+5
    require((tick == ANCHORS[:7]).all() and (future % 4 == 1).all(), 'extension clock')
    vel = d['velocity'][:, :7, 0]
    xyz = d['xyz'][:, :7]
    locked = d['locked'][:, :7, 0]
    require((np.abs(time[future]-time[tick]-5/24) < 3e-6).all(), 'timestamp')
    expected = xyz[..., None, :]+5/24*vel[..., None, :]*np.array([1., -1., 0.])[:, None]
    active = np.broadcast_to(locked[..., None], expected.shape[:-1])
    row, col, z, dep, _, dist = _measure(k, pose, obs['depth_m'], future.ravel(),
                                       expected.reshape(-1, 3, 3), active.reshape(-1, 3))
    row, col, z, dep, dist = (x.reshape(active.shape) for x in (row, col, z, dep, dist))
    available = dep > 0
    passed = available & (dist <= .01)
    end = direction(locked, available, passed)
    mid = direction(locked, d['available'][:, :7, 0], d['accepted'][:, :7, 0])
    added = (row >= 0).sum(-1)
    # One continuous endpoint, three midpoints, three extensions at most.
    logical = (2 + (d['static_row'][:, :7] >= 0) + 8*d['visible'][:, :7] +
               (d['endpoint_row'][:, :7, 0] >= 0) +
               (d['row'][:, :7, 0] >= 0).sum(-1) + added)
    require((logical <= 18).all() and (added <= 3).all(), 'B8 cost')
    return dict(**end, mid=mid['only_positive'], mid_visible=mid['comparable'],
                row=row, col=col, z=z, depth=dep, distance=dist, added=added, logical=logical,
                both=d['both'][:, :, :7, 0])


def main(out, prep, base):
    info = check(base, B7)
    pins = ledger(prep)
    records = {}
    for i in range(90):
        key = str(231+i)
        d = data(base, info, key)
        obs = observation(prep, pins, key)
        require(np.array_equal(d['actions'], obs['actions_m']), 'B7 index')
        result = later(d, obs)
        file = out/(key+'.npz')
        with file.open('xb') as f:
            np.savez_compressed(f, **result)
        records[key] = digest(file)
    dump(out/'done.json', dict(order=info['order'], records=records, parent=B7))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
