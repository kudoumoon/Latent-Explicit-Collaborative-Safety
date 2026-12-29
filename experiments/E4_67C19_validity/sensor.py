"""C19-E1. Seal synchronized horizontal samples. Simulation is confined to this module."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_61_exchange import scene
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.ray_extract import _npz, _checked
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C18_validity import panel, stress


def render(world, angle, width):
    poses = world.poses.copy()
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    poses[8, :3, :3] = [[c, 0., s], [-s, 0., c], [0., -1., 0.]]
    _, z, _ = scene._render(replace(world, poses=poses), 8, width, 480)
    depth = z[239]
    slope = (np.arange(width)+.5-width/2)/(d.K[0, 0]*width/832)
    rays = np.stack((s+c*slope, c-s*slope), -1)
    xyz = np.column_stack((rays*depth[:, None]+[0., -.3], 1.+.5*depth/d.K[1, 1]))
    require(np.isfinite(xyz).all() and np.all(depth > .05)
            and np.all(depth <= np.hypot(3., 3.3)) and np.all(xyz[:, 2] < 1.031),
            'calibration')
    # Independent horizontal unit-ray intersections in metres.
    distance = np.linalg.norm(xyz[:, :2]-[0., -.3], axis=1)
    unit = rays/np.linalg.norm(rays, axis=1, keepdims=True)
    far = np.minimum(3./abs(unit[:, 0]), np.where(unit[:, 1] > 0, 3.3, -2.7)/unit[:, 1])
    for center, r in zip(world.centers, world.radii, strict=True):
        p = center-[0., -.3]
        along = unit @ p
        across = abs(unit[:, 0]*p[1]-unit[:, 1]*p[0])
        valid = (along > 0) & (across <= r)
        near = along[valid]-np.sqrt(r*r-across[valid]**2)
        far[valid] = np.minimum(far[valid], near)
    require(np.allclose(distance, far, atol=1.e-9, rtol=0.), 'horizontal validation')
    return xyz, depth


def main(out, folder):
    m, _, entries = stress.inputs(folder)
    labels = json.loads(_checked(folder/'truth.json', m['truth']))
    narrow, wide, axes = [], [], []
    for i, record in enumerate(labels):
        world, motion = panel.setup(i//9)
        event = panel.EVENTS[i % 9]
        require(record['i'] == i and record['event'] == event, 'registration')
        measured = panel.at(world, event, motion, 8)
        single, depth = render(measured, 0, 832)
        old = _npz(folder/f'new{i:03d}.npz', entries[i]['audit'], ('fresh',))
        require(np.allclose(depth, old['fresh'][239], atol=1e-10, rtol=0), 'original row')
        pair = np.concatenate([render(measured, a, 416)[0] for a in (-20, 20)])
        narrow.append(single)
        wide.append(pair)
        axes.append(world.axes)
    arrays = dict(narrow=np.stack(narrow), wide=np.stack(wide), axes=np.stack(axes))
    require(arrays['narrow'].shape == arrays['wide'].shape == (108, 832, 3), 'rows')
    dump(out/'done.json', dict(parent=stress.PANEL, measurement=d.seal(out/'measurement.npz', arrays),
                               summary=dump(out/'summary.json', dict(histories=108, rays=832,
                                                                    views=[0, -20, 20]))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
