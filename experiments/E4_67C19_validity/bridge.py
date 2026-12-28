"""Controlled D1 generation. Responses, proposals and evaluation labels stay separate."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.directed import DirectedMemory
from wms.spatial import Observation
from experiments.E4_59_recheck import physical
from experiments.E4_61_exchange import scene
from experiments.E4_66C_hy.calibration import calibrate
from experiments.E4_67C4_safety import fixtures as c4
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C18_validity import panel, stress

SPEC = ((25.25, .48, .60), (29., .60, .64), (34.75, .70, .52))
RADII = ((.008, .008), (.008, .020), (.020, .008), (.020, .020))
PHASES = dict(full=None, sparse=0, mirror=3)


def setup(group):
    family, widths = divmod(group, 4)
    angle, a, b = SPEC[family]
    w = scene.make((a, b), RADII[widths], angle=angle)
    return replace(w, poses=c4.world(angle, a, False, True).poses), panel.TRAVEL[(family+widths) % 3]


def visibility(phase):
    require(phase in PHASES.values(), 'phase')
    ok = np.ones((13, 60, 80), bool)
    if phase is not None:
        ok[5:12] = np.arange(80) % 4 == phase
    return ok


def observe(depth, poses, axes, valid):
    data = np.where(valid, depth, np.nan)
    require(np.isfinite(data[valid]).all(), 'sensor')
    bank = DirectedMemory('pose')
    pose = poses @ np.diag([1., -1., -1., 1.])
    for i, view in enumerate(pose):
        if i:
            bank.commit(str(i), pose[i-1:i+1, :3, 3])
            delta = view[:3, 3]-pose[i-1, :3, 3]
        else:
            delta = -view[:3, 2]
        obs = Observation(i, float(i), data[i], valid[i], physical.K, view,
                          1., 0., 'analytic-z-59', True)
        bank.update(obs, delta/np.linalg.norm(delta))
    snap = bank.snapshot()
    require(not snap.reason and snap.tick == 12, 'V3')
    pairs = [(s, length) for s in (0, 1) for length in d.LENGTHS]

    def ask(pair):
        side, length = pair
        return snap.query(f'{side}-{length}', c4.path(axes[side], length))

    answers = list(map(ask, pairs))
    require(answers == list(map(ask, reversed(pairs)))[::-1], 'query mutation')
    return [answers[:3], answers[3:]]


def main(out, root, previous):
    prior, parents = panel.older(root)
    meta = check(previous, stress.PANEL)
    prior.update(x['prefix'] for x in json.loads(_checked(previous/'index.json', meta['index'])))
    require(len(prior) == 54, 'prior uniqueness')
    entries, records, truth = [], [], []
    (out/'numeric').mkdir()
    for group in range(12):
        world, travel = setup(group)
        base = [c4.frame(world, t, 'static') for t in range(13)]
        old = base[4][2]
        loc = np.array(c4.targets(old, world.poses[4], world.axes))
        require(set(d.slate(loc[0])).isdisjoint(d.slate(loc[1])), 'slates')
        first = panel.prefix(np.stack([x[0] for x in base[:5]]))
        require(first not in prior, 'duplicate prefix')
        prior.add(first)
        histories = set()
        for event in panel.EVENTS:
            states, margin = panel.preflight(world, event, travel)
            frames = list(base)
            if event != 'static':
                start = 7 if event.startswith(('color', 'remove')) else 5
                for t in range(start, 13):
                    frames[t] = c4.frame(states[t], t, event)
            rgb, dep = [np.stack([r[j] for r in frames]) for j in (0, 1)]
            require(panel.prefix(rgb) == first and rgb.shape == (13, 480, 832, 3)
                    and dep.shape == (13, 60, 80) and frames[8][2].shape == old.shape == (480, 832)
                    and rgb.dtype == np.uint8 and all(np.isfinite(v).all() and v.min() > 0
                    for v in (dep, old, frames[8][2])), 'measurements')
            i = len(entries)
            name = f'{i:03d}.npz'
            file = panel.save(out/'numeric'/name, rgb=rgb, camera_cv=world.poses,
                              K_rgb=c4.K, t_s=panel.TIMES)
            histories.add(file)
            entries.append(dict(file=file, shape=list(rgb.shape), prefix=first,
                                model=calibrate(c4.K, 832, 480)[0].tolist()))
            obs = panel.save(out/name, dep=dep, old=old, axes=world.axes, loc=loc)
            audit = panel.save(out/('new'+name), fresh=frames[8][2])
            decisions = {}
            for key, phase in PHASES.items():
                mask = visibility(phase)
                answers = observe(dep, world.poses, world.axes, mask)
                if phase is None:
                    require(answers == panel.baseline(dep, world.poses, world.axes), 'full V3')
                else:
                    require(answers == observe(np.where(mask, dep, 0.125), world.poses,
                                               world.axes, mask), 'invisible depth')
                decisions[key] = [[x['decision'] for x in arm] for arm in answers]
            records.append(dict(i=i, obs=obs, audit=audit, decisions=decisions))
            gap, y = panel.reference(states[-1])
            truth.append(dict(i=i, group=group, event=event, y=y, gap=gap, history_gap=margin))
        require(len(histories) == 9, 'duplicate history')
        print('layout', group, len(entries), flush=True)
    require(len(entries) == len(records) == len(truth) == 108, 'scope')
    dump(out/'done.json', dict(index=dump(out/'index.json', entries), v3=dump(out/'v3.json', records),
                               truth=dump(out/'truth.json', truth), parents=parents+[stress.PANEL],
                               histories=len(entries), actions=648))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
