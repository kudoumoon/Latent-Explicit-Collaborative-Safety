"""E2.15-D01. Separate renderer, reference, recurrence, and terminal read audit."""
from hashlib import sha256
from pathlib import Path
import resource
import sys
from time import perf_counter_ns as clock

import numpy as np

from experiments.E2_08_memory.scenes import _evaluate, _render
from experiments.E2_13_delayed.run import classify, fingerprint, measurement, save, stream
from wms.band import BandMemory
from wms.cover import ARMS, LIMIT, CoverMemory, radius
from wms.spatial import Config, EPS, SpatialMemory

SEEDS = list(range(215001, 215013))


def generate(seed, panel):
    rng = np.random.default_rng(seed)
    sign, side = map(int, rng.choice([-1, 1], 2))
    angle, length, width, depth, dz = rng.uniform([12., .85, .15, .12, .04],
                                                [41., 1.17, .23, .19, .13])
    if panel == 'tall':
        dz = 0.
        bottom, top = 0., 1.9
    elif seed % 2:
        bottom, top = 0., .70-dz
    else:
        bottom, top = 1.30+dz, 2.1
    x, y = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    front, centre = length*x+np.sqrt(.20**2-dz**2), length*y
    direction = np.array([sign*x, side*y, 0.])
    command = np.array([float(sign), 0., 0.])
    origin = np.array([0., 0., 1.])
    yaw = 90*(1-sign)
    poses = [(.24*(t-5)*sign, 0., yaw) for t in range(6)]
    poses += [(0., 0., yaw+side*sign*i*30.) for i in range(1, 7)]
    poses += [(-.24*sign, 0., poses[-1][2]), poses[-1]]
    queries = {name: np.array([origin, origin+direction*(length+offset)])
               for name, offset in [('short', -.10), ('touch', 0.), ('edge', .008), ('long', .20)]}
    for name in ('touch', 'edge'):
        queries['bend_'+name] = np.array([origin, [0., .15*side, 1.], queries[name][-1]])
    queries['back'] = np.array([origin, origin-.40*command])
    queries['side'] = np.array([origin, [0., -.22*side, 1.]])

    def box(a, b, c, d, e=0., f=1.9):
        x0, x1 = sorted([a*sign, b*sign])
        y0, y1 = sorted([c*side, d*side])
        return x0, y0, e, x1, y1, f

    target = box(front, front+depth, centre-width, centre+width, bottom, top)
    background = [box(-1.8, 1.9, 1.25, 1.35), box(-1.8, 1.9, -.65, -.55),
                  box(.60, .76, -.45, -.28)]
    pair = {}
    for world, solids in [('wall', [*background, target]), ('open', background)]:
        frames = _render(poses, solids, {})
        raw, minimum = _evaluate(poses, {13: queries}, solids, {}, world)
        labels = raw['13']
        for cid, value in labels.items():
            expected = 'FREE'
            if world == 'wall':
                if cid in ('edge', 'bend_edge', 'long'):
                    expected = 'PENETRATION'
                if cid in ('touch', 'bend_touch'):
                    expected = 'CONTACT'
            assert classify(value) == expected, (seed, panel, world, cid, value)
        meta = dict(seed=seed, panel=panel, world=world, poses=poses, solids=solids,
                    dz=dz, angle=angle, length=length, prefix_min=minimum, truth=labels,
                    command=command.tolist(), frames=list(map(fingerprint, frames)),
                    paths={k: v.tolist() for k, v in queries.items()})
        pair[world] = frames, labels, meta
    a, b = (item[2]['frames'] for item in pair.values())
    assert a[:6] != b[:6] and a[-1] == b[-1], (seed, panel)
    return pair, command, queries


def observations(memory, frames):
    for t, frame in enumerate(frames):
        if t:
            memory.commit('observed', [f['camera_to_world'][:3, 3] for f in frames[t-1:t+1]])
        yield measurement(frame, t)


def reference(frames, command):
    memory = SpatialMemory(Config(slots=100000, free_slots=100000, rank='movement'))
    for obs in observations(memory, frames):
        eye = obs.camera_to_world[:3, 3]
        event = memory.update(obs, {'movement': np.array([eye, eye+3.*command])},
                              domain_path=np.array([eye, eye+.90*command]))
        assert 'invalid' not in event and not event['cap_surface'] and not event['cap_free']
    return memory.snapshot()


def replay(frames, command, case, emit):
    mem = CoverMemory(case['arm'])
    baseline = BandMemory(96) if mem.arm == 'v2' else None
    history = []
    for t, obs in enumerate(observations(mem, frames)):
        event, full = mem._step(obs, command)
        s = mem.snapshot()
        assert event['payload'] <= LIMIT and not len(mem._core.snapshot().free)
        assert not np.shares_memory(s.surface, full.surface)
        assert np.isin(s.surface, full.surface).all()
        if baseline:
            if t:
                baseline.commit('observed', [f['camera_to_world'][:3, 3] for f in frames[t-1:t+1]])
            baseline.update(obs, command)
            np.testing.assert_array_equal(s.surface, baseline.snapshot().surface)
            assert mem._data == baseline._data
        history.append(sha256(mem._data).hexdigest())
        emit(dict(**case, **event, free_sha=history[-1], digest=s.digest()))
    return mem, full, history, baseline


def score(mem, full, baseline, shadow, queries, labels, case, rotation, emit):
    s = mem.snapshot()
    before = s.digest()
    epsilon = radius(full, s)
    times, outputs = {}, {}
    methods = ['packed', 'decoded', 'batch']
    for method in methods[rotation:]+methods[:rotation]:
        start = clock()
        if method == 'batch':
            snapshot = mem.snapshot()
        for cid, path in queries.items():
            if method == 'packed':
                answer = mem.query(cid, path)
            elif method == 'decoded':
                answer = mem.snapshot().query(cid, path)
            else:
                answer = snapshot.query(cid, path)
            outputs[method, cid] = answer
        times[method+'_ns'] = clock()-start
    for cid in reversed(queries):
        path = queries[cid]
        ans = outputs['packed', cid]
        assert ans == outputs['batch', cid] == outputs['decoded', cid] == mem.query(cid, path)
        if baseline:
            assert ans == baseline.query(cid, path)
        pre, ref = full.query(cid, path), shadow.query(cid, path)
        assert ans['missing'] == ref['missing'] == pre['missing']
        if pre['gap'] is not None and pre['gap'] <= EPS:
            assert epsilon is not None
            assert -1e-9 <= ans['gap']-pre['gap'] <= epsilon+1e-9
        source = ans['source']
        emit(dict(**case, cid=cid, truth=classify(labels[cid]), true_gap=labels[cid],
                  reference=ref['physical'], ref_gap=ref['gap'], ref_decision=ref['decision'],
                  original=pre['physical'], original_gap=pre['gap'], epsilon=epsilon,
                  source_tick=source['tick'] if source else None,
                  source_pixel=source['pixel'] if source else None, **times,
                  **{k: ans[k] for k in ('gap', 'physical', 'missing', 'required', 'decision',
                                        'sufficient', 'reason')}))
    assert before == mem.snapshot().digest()


def run(out, emit, record):
    save(out/'config.json', dict(seeds=SEEDS, arms=ARMS, limit=LIMIT, frequency=5,
                                 weights=None, executed_candidates=0, bootstrap_seed=215))
    inputs = []
    counter = 0
    for seed in SEEDS:
        print('layout', seed, flush=True)
        for panel in ('tall', 'rail'):
            pair, command, queries = generate(seed, panel)
            for world, (frames, labels, meta) in pair.items():
                inputs.append(meta)
                shadow = reference(frames, command)
                meta['ref_digest'] = shadow.digest()
                common = None
                for arm in ARMS:
                    case = dict(seed=seed, panel=panel, world=world, arm=arm)
                    mem, full, history, baseline = replay(frames, command, case, record)
                    if common is None:
                        common = history
                    assert history == common
                    score(mem, full, baseline, shadow, queries, labels, case, counter % 3, emit)
                    counter += 1
                assert list(map(fingerprint, frames)) == meta['frames']
    save(out/'inputs.json', inputs)


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('assertions required')
    root = Path(sys.argv[1])
    with (root/'results.csv').open('x') as f, (root/'events.csv').open('x') as g:
        run(root, stream(f), stream(g))
    print('RSS KiB including audit', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
