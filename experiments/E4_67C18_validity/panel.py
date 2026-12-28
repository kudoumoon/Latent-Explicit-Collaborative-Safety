"""E1. Controlled development histories for the frozen C4 and C17-C interfaces."""
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.spatial import Body, EPS
from experiments.E4_59_recheck.physical import replay
from experiments.E4_61_exchange import scene
from experiments.E4_66C_hy.calibration import calibrate, path_cv
from experiments.E4_67C4_safety import fixtures as c4
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C16_value import controlled as d

FAMILIES = ((26.75, .60, .72), (30.25, .68, .56), (33.25, .74, .60))
RADII = ((.008, .008), (.008, .016), (.016, .008), (.016, .016))
TRAVEL = (.12, .16, .20)
EVENTS = ('static', 'color0', 'color1', 'remove0', 'remove1',
          'inward0', 'inward1', 'retreat0', 'retreat1')
TIMES = np.arange(13)/24


def setup(group):
    require(0 <= group < 12, 'layout')
    family, widths = divmod(group, 4)
    angle, a, b = FAMILIES[family]
    world = scene.make((a, b), RADII[widths], angle=angle)
    return (replace(world, poses=c4.world(angle, a, False, True).poses),
            TRAVEL[(family+widths) % len(TRAVEL)])


def at(world, event, travel, t):
    require(event in EVENTS and t in range(13) and travel in TRAVEL, 'condition')
    if t <= 4 or event == 'static' or event.startswith('color'):
        return world
    side = int(event[-1])
    if event.startswith('remove'):
        if t < 7:
            return world
        keep = [1-side]
        return replace(world, centers=world.centers[keep], radii=world.radii[keep])
    sign = -1 if event.startswith('inward') else 1
    centers = world.centers.copy()
    centers[side] += sign*travel*(min(t, 8)-4)/4*world.axes[side]
    return replace(world, centers=centers)


def preflight(world, event, travel):
    """Exact segment minimum in relative coordinates, including the approach."""
    pose = world.poses
    require(np.array_equal(pose[4], pose[8]) and np.array_equal(pose[-1, :3, 3], [0., 0., 1.])
            and path_cv(pose, TIMES).shape == (4, 4, 4)
            and np.allclose(np.linalg.norm(world.axes, axis=1), 1.), 'registration')
    frames = [at(world, event, travel, t) for t in range(13)]
    clearances = []
    for t, (a, b) in enumerate(zip(frames, frames[1:]), start=1):
        # Removal occurs at the right endpoint. Keep both posts through that interval.
        end = b.centers if len(a.centers) == len(b.centers) else a.centers
        start = a.centers-pose[t-1, :2, 3]
        change = end-pose[t, :2, 3]-start
        speed2 = np.sum(change**2, axis=1)
        fraction = np.divide(-np.sum(start*change, axis=1), speed2,
                             out=np.zeros_like(speed2), where=speed2 > 0)
        closest = start+np.clip(fraction, 0., 1.)[:, None]*change
        clearances.append(float((np.linalg.norm(closest, axis=1)-a.radii-Body.radius).min()))
    require(min(clearances) > EPS and all(
        np.array_equal(f.centers, frames[8].centers) and np.array_equal(f.radii, frames[8].radii)
        for f in frames[9:]), 'unsafe history or changing review')
    return frames, min(clearances)


def reference(post):
    """Private, continuous segment to vertical cylinder distance, independent of depth."""
    gap, y = [], []
    for s, axis in enumerate(post.axes):
        along = post.centers @ axis
        across = post.centers @ np.array([-axis[1], axis[0]])
        values, labels = [], []
        for length in c4.LENGTHS:
            delta = np.maximum(-along, np.maximum(0., along-length))
            value = float((np.hypot(across, delta)-post.radii-Body.radius).min())
            label = 'PENETRATION' if value < -EPS else 'FREE' if value > EPS else 'CONTACT'
            require(label == scene.truth(post, s, length), 'analytic label disagreement')
            values.append(value)
            labels.append(label)
        gap.append(values)
        y.append(labels)
    return gap, y


def prefix(rgb):
    return hashlib.sha256(rgb[:5].tobytes()).hexdigest()


def older(root):
    from experiments.E4_67C17_intent.transfer import Archive
    c = Archive(root, 's67c4scene1')
    a = d.Archive(root, 'panel')
    previous = json.loads(a.read('index.json'))
    require(len(c.index) == 108 and len(previous) == 168, 'prior size')
    four = []
    for i, entry in enumerate(c.index):
        name = f'numeric/{i:03d}.npz'
        require(entry['file'] == c.pins[name], 'C4 numeric digest')
        with np.load(io.BytesIO(c.read(name)), allow_pickle=False) as data:
            four.append(prefix(data['rgb']))
    five = [row['prefix'] for row in previous]
    require(len(set(four)) == 18 and len(set(five)) == 24
            and set(four).isdisjoint(five), 'prior prefix registration')
    return set(four+five), [c.pins['index.json'], a.pins['index.json']]


def save(file, **arrays):
    with file.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    return digest(file)


def baseline(depth, poses, axes):
    snap, _ = replay(depth, poses @ np.diag([1., -1., -1., 1.]))
    requests = [(s, length) for s in (0, 1) for length in c4.LENGTHS]

    def query(pair):
        s, length = pair
        return snap.query(f'{s}-{length}', c4.path(axes[s], length))

    answers = list(map(query, requests))
    require(answers == list(map(query, reversed(requests)))[::-1]
            and all(q['decision'] in d.OUTCOMES for q in answers), 'V3 replay')
    return [answers[:3], answers[3:]]


def main(out, root):
    prior, parents = older(root)
    numeric = out/'numeric'
    numeric.mkdir()
    entries, records, truth = [], [], []
    prefixes = set()
    for group in range(12):
        world, travel = setup(group)
        base = [c4.frame(world, t, 'static') for t in range(13)]
        old = base[4][2]
        loc = np.array(c4.targets(old, world.poses[4], world.axes))
        require(set(d.slate(loc[0])).isdisjoint(d.slate(loc[1])), 'overlapping review windows')
        first = prefix(np.stack([row[0] for row in base[:5]]))
        require(first not in prior and first not in prefixes, 'duplicate RGB prefix')
        prefixes.add(first)
        histories = set()
        for event in EVENTS:
            states, clearance = preflight(world, event, travel)
            frames = list(base)
            if event != 'static':
                start = 7 if event.startswith(('color', 'remove')) else 5
                for t in range(start, 13):
                    frames[t] = c4.frame(states[t], t, event)
            rgb, dep = [np.stack([row[j] for row in frames]) for j in (0, 1)]
            fresh = frames[8][2]
            require(prefix(rgb) == first and rgb.shape == (13, 480, 832, 3)
                    and rgb.dtype == np.uint8 and dep.shape == (13, 60, 80)
                    and fresh.shape == old.shape == (480, 832)
                    and all(x.dtype == np.float64 and np.isfinite(x).all() and x.min() > 0.
                            for x in (dep, old, fresh)), 'panel measurements')
            histories.add(hashlib.sha256(rgb.tobytes()).digest())
            i = len(entries)
            name = f'{i:03d}.npz'
            file = save(numeric/name, rgb=rgb, camera_cv=world.poses, K_rgb=c4.K, t_s=TIMES)
            entries.append(dict(file=file, shape=[13, 480, 832], prefix=first,
                                model=calibrate(c4.K, 832, 480)[0].tolist()))
            obs = save(out/name, dep=dep, old=old, axes=world.axes, loc=loc)
            audit = save(out/('new'+name), fresh=fresh)
            records.append(dict(i=i, obs=obs, audit=audit, query=baseline(dep, world.poses, world.axes)))
            gap, y = reference(states[-1])
            truth.append(dict(i=i, group=group, event=event, y=y, gap=gap, history_gap=clearance,
                              family=group//4, spec=FAMILIES[group//4], radii=world.radii.tolist(),
                              travel_m=travel if event.startswith(('inward', 'retreat')) else 0.))
        require(len(histories) == 9, 'duplicate event RGB history')
        print('layout', group, len(entries), flush=True)
    require(len(entries) == len(records) == len(truth) == 108 and len(prefixes) == 12, 'scope')
    receipt = dict(index=dump(out/'index.json', entries), v3=dump(out/'v3.json', records),
                   truth=dump(out/'truth.json', truth), parents=parents, histories=108, actions=648)
    print('receipt', dump(out/'done.json', receipt), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
