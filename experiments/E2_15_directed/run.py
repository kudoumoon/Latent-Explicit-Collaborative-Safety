"""Pitched observation prefixes. No labels enter recurrent selection."""
from hashlib import sha256
from pathlib import Path
import resource
import sys
from time import perf_counter_ns as clock
import zlib

import numpy as np
import pybullet as pb

from experiments.E2_08_memory.scenes import _ROOM, _SENSOR, _add_box
from experiments.E2_13_delayed.run import classify, fingerprint, save, stream
from experiments.E2_15_cover.run import generate, observations
from wms.camera import capture
from wms.cover import LIMIT
from wms.directed import ARMS, DirectedMemory
from wms.spatial import Config, SpatialMemory

SEEDS = list(range(215101, 215113))


def render(meta):
    rng = np.random.default_rng([meta['seed'], 21502])
    phase, amplitude = rng.uniform(0., 2*np.pi), rng.uniform(5., 15.)
    pitch = amplitude*np.sin(phase+np.pi*np.arange(14)/7)
    meta['pitch'] = pitch.tolist()
    frames = []
    client = pb.connect(pb.DIRECT)
    if client < 0:
        raise RuntimeError('could not connect to DIRECT')
    try:
        for b in (*_ROOM, *meta['solids']):
            _add_box(pb, client, b)
        for (x, y, yaw), angle in zip(meta['poses'], pitch):
            a = np.deg2rad(yaw)
            eye = [x,y,1.]
            target = [x+np.cos(a),y+np.sin(a),1.+np.tan(np.deg2rad(angle))]
            raw = capture(client, eye, target, **_SENSOR)
            frame = {k: raw[k] for k in ('rgb','valid','depth','K','camera_to_world')}
            frame['K'][:2, 2] = (40.,29.)
            frame['camera_to_world'][:3, 3] = eye
            frames.append(frame)
    finally:
        pb.disconnect(physicsClientId=client)
    meta['frames'] = list(map(fingerprint, frames))
    return frames


def reference(frames, cmd, fixed):
    m = SpatialMemory(Config(slots=100000, free_slots=100000, rank='movement'))
    for obs in observations(m, frames):
        c = obs.camera_to_world[:3, 3]
        path = None if fixed else np.array([c,c+.90*cmd])
        e = m.update(obs, {'movement': np.array([c,c+3.*cmd])}, domain_path=path)
        assert 'invalid' not in e and not e['cap_surface'] and not e['cap_free']
    return m.snapshot()


def replay(case, frames, command, emit):
    m = DirectedMemory(case['arm'])
    history = []
    for obs in observations(m, frames):
        event, full, kept = m._step(obs, command)
        s = m.snapshot()
        assert not np.shares_memory(s.surface, full.surface)
        assert not len(m._core.snapshot().free) and event['payload'] <= LIMIT
        assert np.isin(s.surface, full.surface).all()
        canonical = np.sort(s.free)
        np.testing.assert_array_equal(canonical, np.sort(kept))
        history.append((sha256(canonical.tobytes()).hexdigest(),event['cap_free']))
        emit(dict(**case, **event, free_sha=history[-1][0], digest=s.digest(),
                  sources=len(np.unique(s.free['t']))))
    return m, history


def score(m, shadow, case, queries, labels, emit):
    start = clock()
    state = m.snapshot()
    answers = {cid: state.query(cid, path) for cid, path in queries.items()}
    elapsed = clock()-start
    before = state.digest()
    for cid in reversed(queries):
        ans = answers[cid]
        assert ans == m.query(cid, queries[cid])
        ref = shadow.query(cid, queries[cid])
        assert ans['gap'] is not None and ref['gap'] is not None
        if m.codec != 'sparse':
            assert ans['missing'] == ref['missing']
        source = ans['source']
        emit(dict(**case, cid=cid, endpoint=cid.removeprefix('bend_'), truth=classify(labels[cid]),
                  true_gap=labels[cid], reference=ref['physical'], ref_gap=ref['gap'],
                  ref_decision=ref['decision'], batch_ns=elapsed,
                  source_tick=source['tick'], source_pixel=source['pixel'],
                  **{k: ans[k] for k in ('gap','physical','missing','required','decision',
                                        'sufficient','reason')}))
    assert before == m.snapshot().digest()


def run(root, emit, record):
    save(root/'config.json', dict(seeds=SEEDS, arms=ARMS, limit=LIMIT, frequency=5,
                                  bootstrap_seed=21502, weights=None, executed_candidates=0,
                                  zlib=zlib.ZLIB_RUNTIME_VERSION))
    inputs = []
    for seed in SEEDS:
        print('layout', seed, flush=True)
        for panel in ('tall','rail'):
            pair, command, queries = generate(seed, panel)
            pitched = {w: render(v[2]) for w,v in pair.items()}
            a, b = (v[2]['frames'] for v in pair.values())
            assert a[:6] != b[:6] and a[-1] == b[-1]
            for world, (_, labels, meta) in pair.items():
                frames = pitched[world]
                refs = {k: reference(frames, command, k) for k in (True, False)}
                meta['refs'] = {str(k): v.digest() for k,v in refs.items()}
                inputs.append(meta)
                for arm in ARMS:
                    case = dict(seed=seed, panel=panel, world=world, arm=arm)
                    m, history = replay(case, frames, command, record)
                    if arm == 'xy':
                        common = history
                    if not m.fixed:
                        truncated = False
                        for (key, cap), (target, _) in zip(history, common):
                            truncated |= bool(cap)
                            assert (m.codec == "sparse" and truncated) or key == target
                    score(m, refs[m.fixed], case, queries, labels, emit)
                assert list(map(fingerprint, frames)) == meta['frames']
    save(root/'inputs.json', inputs)


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('assertions required')
    root = Path(sys.argv[1])
    with (root/'results.csv').open('x') as f, (root/'events.csv').open('x') as g:
        run(root, stream(f), stream(g))
    print('RSS KiB including audit', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
