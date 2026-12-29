"""Controlled independent measurement at clock 12/24. No inference in this process."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import replay
from experiments.E4_67C18_validity import stress, panel
from experiments.E4_67C19_validity import sensor, expiry
from wms.safemove import require


def main(out, folder, archived):
    _, _, rows = stress.inputs(folder)
    xyz, axes = [], []
    for i, row in enumerate(rows):
        require(row['i'] == i, 'controlled history')
        w, displacement = panel.setup(i//9)
        states, _ = panel.preflight(w, panel.EVENTS[i % 9], displacement)
        final = states[12]
        # render() uses pose slot 8 as the fixed rig extrinsics, not the user's new pose.
        require(np.array_equal(final.poses[8, :3, 3], [0., -.3, 1.]), 'fixed instrument')
        xyz.append(np.concatenate([sensor.render(final, a, 416)[0] for a in (-20., 20.)]))
        axes.append(final.axes)
    fresh = dict(wide=np.stack(xyz), axes=np.stack(axes))
    stamp = d.seal(out/'measurement.npz', fresh)
    past = replay.load(archived, expiry.SOURCE, 'measurement', ('wide', 'axes'))
    delta = np.max(np.abs(fresh['wide']-past['wide']))
    require(delta <= 1.e-9 and np.array_equal(fresh['axes'], past['axes']), 'stationary period')
    summary = dict(histories=len(rows), columns=832, age_change=4/24, max_delta=float(delta))
    dump(out/'done.json', dict(panel=stress.PANEL, archived=expiry.SOURCE, measurement=stamp,
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
