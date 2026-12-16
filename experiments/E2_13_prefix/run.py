"""Post-hoc diagnostic on all D01 frames, keeping the original labels separate."""
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns as clock
import numpy as np

from experiments.E2_13_delayed.run import (SEEDS, BUDGETS, paired, measurement, save,
                                           stream, classify, fingerprint)
from wms.spatial import SpatialMemory, Config, distances, EPS

ARMS = ('A00', 'A10', 'A01', 'A11', 'ray', 'ball', 'wide', 'axis', 'fan', 'wrong', 'switch')
PARENT = Path('outputs/E2_13_delayed/run_20261216_140438_566881')


def options(arm, eye, command, tick):
    direction = -command if arm == 'wrong' or (arm == 'switch' and tick > 0) else command
    segment = np.array([eye, eye + .9 * direction])
    fixed = arm in ('wide', 'axis', 'fan', 'ball')
    dirs = [direction]
    if arm in ('axis', 'fan'):
        dirs = [np.array([1., 0., 0.]), np.array([-1., 0., 0.])]
        if arm == 'fan':
            dirs += [np.array([x, y, 0.]) / np.hypot(x, y)
                     for y in (-1, 1) for x in (-1, 0, 1)]
    offers = {i: np.array([eye, eye + (3. if arm == 'ray' else .9) * v])
              for i, v in enumerate(dirs)}
    return dict(offers=offers, domain_path=None if fixed else segment,
                radius=3. if fixed and arm != 'ball' else 2.25, rank='movement',
                prefix_surface=arm not in ('A00', 'A01', 'ray'),
                prefix_free=arm not in ('A00', 'A10', 'ray'))


def replay(frames, arm, command, slots, case, log):
    m = SpatialMemory(Config(slots=slots[0], free_slots=slots[1]))
    pools = []
    for t, f in enumerate(frames):
        if t:
            m.commit('script', [p['camera_to_world'][:3, 3] for p in frames[t-1:t+1]])
        start = clock()
        e = m.update(measurement(f, t), **options(arm, f['camera_to_world'][:3, 3], command, t))
        ns = clock() - start
        assert 'invalid' not in e
        s = m.snapshot()
        sh, fh = [sha256(p.tobytes()).hexdigest() for p in (s.surface, s.free)]
        pools.append((sh, fh))
        log(dict(**case, **e, update_ns=ns, digest=s.digest(), limit=s.config.limit,
                 surface_sha=sh, free_sha=fh))
    return m.snapshot(), np.array(pools)


def run(out, emit, log):
    meta = json.loads((PARENT / 'inputs.json').read_text())
    inputs = []
    budgets = {k: BUDGETS[k] for k in ('normal', 'tight')}
    save(out / 'config.json', dict(budgets=budgets, arms=ARMS, weights=None,
                                    seeds=SEEDS, executed_candidates=0))
    for seed in SEEDS:
        print('layout', seed, flush=True)
        for panel, steps in [('far', 5), ('near', 2)]:
            pair, command, queries = paired(seed, steps)
            for world, (frames, labels, info) in pair.items():
                entry = dict(seed=seed, panel=panel, world=world, **info)
                assert json.loads(json.dumps(entry)) == meta[len(inputs)]
                inputs.append(entry)
                for budget, slots in budgets.items():
                    pools = {}
                    for arm in ARMS:
                        case = dict(seed=seed, panel=panel, world=world, budget=budget, arm=arm)
                        s, pools[arm] = replay(frames, arm, command, slots, case, log)
                        before = s.digest()
                        answers = {}
                        for cid, path in queries.items():
                            start = clock()
                            ans = s.query(cid, path)
                            elapsed = clock() - start
                            answers[cid] = ans
                            hit = distances(s.surface['p'], path, .30) - .20 < -EPS
                            src = ans['source']
                            emit(dict(**case, cid=cid, ref=labels[cid], truth=classify(labels[cid]),
                                      query_ns=elapsed, source_tick=src['tick'] if src else None,
                                      source_pixel=src['pixel'] if src else None,
                                      old_hits=int((hit & (s.surface['t'] == 0)).sum()),
                                      **{k: ans[k] for k in ('physical', 'decision', 'gap', 'missing',
                                                            'required', 'reason', 'sufficient')}))
                        for cid in reversed(queries):
                            assert answers[cid] == s.query(cid, queries[cid])
                        assert before == s.digest()
                    for x, y, pool in [('A00', 'A01', 0), ('A10', 'A11', 0),
                                       ('A00', 'A10', 1), ('A01', 'A11', 1)]:
                        assert np.array_equal(pools[x][:, pool], pools[y][:, pool])
                assert info['frames'] == list(map(fingerprint, frames))
    assert len(inputs) == len(meta)
    save(out / 'inputs.json', inputs)


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('require assertions')
    root = Path(sys.argv[1])
    with (root / 'results.csv').open('x') as f, (root / 'events.csv').open('x') as g:
        run(root, stream(f), stream(g))
    print('process peak RSS KiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
