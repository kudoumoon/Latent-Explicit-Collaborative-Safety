"""Continuous synthetic observations. Hidden geometry is used only in evaluation."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter_ns as clock
import resource

import numpy as np

from experiments.E2_08_memory.scenes import _render, _evaluate
from experiments.E2_13_delayed.run import classify, fingerprint, measurement, save, stream
from wms.spatial import Body, EPS, _array, distances
from wms.witness import WitnessMemory, directions, boundary_ids

SEEDS = list(range(214001, 214013))
ARMS = ('dual', 'ray', 'fan', 'inner', 'fixed', 'ball')
BUDGETS = dict(normal=(256, 1600), tight=(96, 800))


def vector(degrees):
    a = np.deg2rad(degrees)
    return np.array([np.cos(a), np.sin(a), 0.])


def generate(seed, panel):
    rng = np.random.default_rng(seed)
    sign = int(rng.choice([-1, 1]))
    yaw = (180 if sign < 0 else 0) + rng.uniform(-10., 10.)
    offset = (seed - SEEDS[0]) % 4
    side = 1 if offset < 2 else -1
    angle = side * (22.5 * (1 + offset % 2) - (11.25 if panel == 'off' else 0.))
    length, width, thickness, height = rng.uniform([.82, .13, .1, 1.5], [1.25, .26, .24, 2.1])
    command = vector(yaw)
    origin = np.array([0., 0., 1.])
    u = vector(yaw + angle)
    queries = {k: np.array([origin, origin + d*u]) for k, d in
               [('short', length-.1), ('touch', length), ('edge', length+.008), ('long', length+.24)]}
    queries['back'] = np.array([origin, origin - .4*command])
    queries['side'] = np.array([origin, origin + .95*vector(yaw-side*45)])
    mid = origin + .30*command
    queries['bend'] = np.array([origin, mid, mid + .65*vector(yaw-side*60)])
    poses = [(*(.24*(i-5)*command[:2]), yaw) for i in range(6)]
    poses += [(0., 0., yaw + side*i*30.) for i in range(1, 7)]
    poses += [(*(-.24*command[:2]), yaw+side*180.), (0., 0., yaw+side*180.)]
    x, y, _ = queries['touch'][-1]
    lo, hi = sorted((x + .20*sign, x + (.20+thickness)*sign))
    wall = (lo, y-width, 0., hi, y+width, height)
    pair = {}
    for world, solids in [('wall', [wall]), ('open', [])]:
        frames = _render(poses, solids, {})
        last = len(poses)-1
        gt, clear = _evaluate(poses, {last: queries}, solids, {}, world)
        labels = gt[str(last)]
        if world == 'wall':
            assert classify(labels['touch']) == 'CONTACT'
            assert {c for c, v in labels.items() if classify(v) == 'PENETRATION'} == {'edge', 'long'}
        else:
            assert all(classify(v) == 'FREE' for v in labels.values())
        meta = dict(seed=seed, world=world, panel=panel, poses=poses, boxes=solids,
                    length=length, angle=angle, clearance=clear, frames=list(map(fingerprint, frames)),
                    command=command.tolist(), queries={k: v.tolist() for k, v in queries.items()})
        pair[world] = frames, labels, meta
    a, b = (v[2]['frames'] for v in pair.values())
    assert a[:6] != b[:6] and a[-1] == b[-1], (seed, panel)
    return pair, command, queries


def replay(frames, command, arm, slots, case, emit):
    memory = WitnessMemory(*slots, arm=arm)
    free_history = []
    for t, frame in enumerate(frames):
        if t:
            memory.commit('observed', [f['camera_to_world'][:3, 3] for f in frames[t-1:t+1]])
        obs = measurement(frame, t)
        start = clock()
        e, full = memory._step(obs, command)
        ns = clock()-start
        assert 'invalid' not in e
        state = memory.snapshot()
        assert state.payload <= memory.budget.limit
        assert not np.shares_memory(state.surface, full.surface)
        assert not np.shares_memory(state.free, full.free)
        assert np.isin(state.surface, full.surface).all()
        np.testing.assert_array_equal(state.free, full.free[:slots[1]])
        free_history.append(sha256(state.free.tobytes()).hexdigest())
        split = 0
        if arm == 'dual':
            for d in directions(command):
                split += int(len(boundary_ids(full.surface['p'], np.array(full.origin), [d])) == 2)
        emit(dict(**case, **e, limit=memory.budget.limit, update_ns=ns, free_sha=free_history[-1],
                  digest=state.digest(), split_rays=split if arm == 'dual' else None))
    return state, full, free_history


def inner_subset(full, command, slots):
    keep = boundary_ids(full.surface['p'], np.array(full.origin), directions(command), contact=False)
    order = np.arange(len(full.surface))
    chosen = np.r_[keep, order[~np.isin(order, keep)]][:slots[0]]
    return replace(full, surface=_array(full.surface[chosen]), free=_array(full.free[:slots[1]]))


def score(state, full, queries, command, slots, labels, case, emit):
    before = state.digest()
    control = inner_subset(full, command, slots)
    answers = {}
    for cid, path in queries.items():
        original = full.query(cid, path)
        inner = control.query(cid, path)
        start = clock()
        ans = state.query(cid, path)
        ns = clock()-start
        answers[cid] = ans
        source = ans['source']
        on_ray = cid in ('side', 'back') or (case['panel'] == 'aligned' and cid != 'bend')
        emit(dict(**case, cid=cid, on_ray=int(on_ray), truth=classify(labels[cid]), ref=labels[cid],
                  query_ns=ns, source_tick=source['tick'] if source else None,
                  source_pixel=source['pixel'] if source else None,
                  original=original['physical'], pre_action=original['decision'],
                  inner_only=inner['physical'], **{k: ans[k] for k in
                  ('physical', 'decision', 'gap', 'missing', 'required', 'reason', 'sufficient')}))
    for cid in reversed(queries):
        assert state.query(cid, queries[cid]) == answers[cid]
    assert before == state.digest()


def run(out, emit, record):
    inputs = []
    save(out/'config.json', dict(seeds=SEEDS, arms=ARMS, budgets=BUDGETS, frequency=5,
                                 weights=None, executed_candidates=0, directions=16))
    for seed in SEEDS:
        print('layout', seed, flush=True)
        for panel in ('aligned', 'off'):
            pair, command, queries = generate(seed, panel)
            for world, (frames, labels, meta) in pair.items():
                inputs.append(meta)
                for budget, slots in BUDGETS.items():
                    common = None
                    for arm in ARMS:
                        case = dict(seed=seed, panel=panel, world=world, budget=budget, arm=arm)
                        state, full, history = replay(frames, command, arm, slots, case, record)
                        if arm == 'dual':
                            common = history
                        elif arm != 'ball':
                            assert history == common
                        score(state, full, queries, command, slots, labels, case, emit)
                assert list(map(fingerprint, frames)) == meta['frames']
    save(out/'inputs.json', inputs)


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('assertions required')
    root = Path(sys.argv[1])
    with (root/'results.csv').open('x') as f, (root/'events.csv').open('x') as g:
        run(root, stream(f), stream(g))
    print('RSS KiB including audit', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
