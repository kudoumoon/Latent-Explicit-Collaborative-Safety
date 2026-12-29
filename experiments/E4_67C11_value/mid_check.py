"""B5. Offline challenge using only previously unqueried midpoint depth."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from .paired_check import _project, _xyz, _read, VELOCITIES, STATIC, LAG, ANCHORS, _calibration
from .pair_run import observation, ledger, B4, PINS
from .panels import check
from .intake import digest, dump


def midpoint(facts, k, pose, time, d):
    tick, xyz = facts['tick'], facts['xyz']
    require(np.array_equal(tick, np.broadcast_to(ANCHORS, tick.shape)), 'anchor clock')
    mid = tick-LAG//2
    require((mid % 4 == 2).all(), 'overlapping depth times')
    speeds = np.asarray(VELOCITIES)
    support = facts['deeper'][..., None] & facts['matched']
    support[..., STATIC] = False
    # Test both directions of every endpoint-qualified hypothesis. No re-selection.
    require(np.array_equal(speeds, -speeds[::-1]), 'velocity pairing')
    select = support | support[..., ::-1]
    predicted = xyz[:, :, None, :]+(time[mid]-time[tick])[..., None, None]*speeds
    row, col, z = _project(k, pose, mid.ravel(), predicted.reshape(-1, 9, 3), select.any(2).ravel())
    row, col, z = (a.reshape(select.shape) for a in (row, col, z))
    active = select & (row >= 0)
    depth = np.zeros_like(z)
    a, b, c = np.nonzero(active)
    depth[active] = _read(d, mid[a, b], row[active], col[active])
    available = depth > 0.
    pos = _xyz(k, pose, mid[:, :, None], row, col, depth)
    distance = np.where(available, np.linalg.norm(pos-predicted, axis=-1), 0.)
    matched = available & (distance <= .010)
    return dict(locked=support, midpoint=mid, accepted=matched, available=available, distance=distance,
                row=row, col=col, z=z, depth=depth, reads=active.sum(axis=(1, 2)))


def main(out, prep, endpoints, pin):
    info = check(endpoints, pin)
    pins = ledger(prep)
    require(info['prep'] == PINS['prep1'] and info['foreground'] == B4 and
            digest(endpoints/'addresses.npz') == info['proposals'] and len(info['order']) == 22,
            'endpoint provenance')
    records = {}
    with np.load(endpoints/'addresses.npz', allow_pickle=False) as f:
        addresses = np.stack([f[k] for k in info['order']])
    for i in range(90):
        key = f'{231+i:03d}'
        name = key+'.npz'
        require(digest(endpoints/name) == info['records'][key], 'endpoint checksum')
        with np.load(endpoints/name, allow_pickle=False) as f:
            facts = dict(f)
        require(np.array_equal(facts['indices'], addresses[:, i]), 'nomination order')
        obs = observation(prep, pins, key)
        require(np.array_equal(facts['actions'], obs['actions_m']), 'action order')
        k, pose, clock = _calibration(obs['K_rgb'], obs['camera_cv'], obs['t_s'])
        result = midpoint(facts, k, pose, clock, obs['depth_m'])
        with (out/name).open('xb') as f:
            np.savez_compressed(f, **result)
        records[key] = digest(out/name)
        if (i+1) % 10 == 0:
            print('midpoint', i+1, flush=True)
    dump(out/'done.json', dict(records=records, endpoint=pin, order=info['order'], prep=info['prep']))


if __name__ == '__main__':
    out, prep, endpoints, pin = sys.argv[1:]
    main(Path(out), Path(prep), Path(endpoints), pin)
