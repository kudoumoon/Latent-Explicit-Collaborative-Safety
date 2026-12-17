"""Fixed-height free evidence. Exact untruncated reference is evaluator-only."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import resource
import sys
from time import perf_counter_ns as clock
import numpy as np

from experiments.E2_13_delayed.run import classify, fingerprint, measurement, save, stream
from experiments.E2_14_witness.run import generate
from wms.band import BandMemory, band_rows
from wms.spatial import _key
from wms.witness import WitnessMemory

SEEDS = list(range(214101, 214113))
ARMS = dict(band=('band', 'fan', False), raw=('raw', 'fan', False),
            slab=('slab', 'fan', False), sparse=('sparse', 'fan', False),
            fixed=('band', 'fan', True), ray=('band', 'ray', False),
            dual=('band', 'dual', False), fair_fixed=('sparse', 'fan', True),
            fair_ray=('sparse', 'ray', False))
BUDGETS = dict(normal=256, tight=96)


def ordered(f):
    return f[np.argsort(_key(f['cell']))]


def reference(frames, command, fixed):
    ref = WitnessMemory(slots=96, free_slots=100000, arm='ray')
    pools = []
    for t, frame in enumerate(frames):
        if t:
            ref.commit('script', [x['camera_to_world'][:3, 3] for x in frames[t-1:t+1]])
        obs = measurement(frame, t)
        e, full = ref._step(obs, command, fixed_domain=fixed)
        assert e['cap_free'] == 0
        pools.append(ordered(band_rows(full.free)))
    return pools


def replay(frames, command, slots, case, emit, refs):
    codec, surface, fixed = ARMS[case['arm']]
    model = BandMemory(slots, codec=codec, surface=surface, fixed=fixed)
    hashes = []
    for t, frame in enumerate(frames):
        if t:
            model.commit('script', [x['camera_to_world'][:3, 3] for x in frames[t-1:t+1]])
        obs = measurement(frame, t)
        start = clock()
        event = model.update(obs, command)
        ns = clock()-start
        state = model.snapshot()
        assert event['payload'] <= model.limit and len(model._core.snapshot().free) == 0
        obs_free, truth_free = ordered(band_rows(state.free)), refs[fixed][t]
        found = np.isin(_key(truth_free['cell']), _key(obs_free['cell']))
        assert np.array_equal(obs_free, truth_free[found])
        if codec == 'band':
            assert np.array_equal(obs_free, truth_free)
        hashes.append(sha256(state.surface.tobytes()).hexdigest())
        emit(dict(**case, **event, update_ns=ns, surface_sha=hashes[-1],
                  digest=state.digest(), band_cells=len(obs_free), reference_cells=len(truth_free),
                  omitted=int((~found).sum()), reference_sha=sha256(truth_free.tobytes()).hexdigest(),
                  packed_sha=sha256(model._data).hexdigest()))
    return model, hashes


def score(model, queries, labels, reference_free, case, emit):
    state = model.snapshot()
    before = state.digest()
    ref = replace(state, free=reference_free)
    answers = {}
    for cid, path in queries.items():
        start = clock()
        ans = model.query(cid, path)
        ns = clock()-start
        answers[cid] = ans
        full = ref.query(cid, path)
        assert full['physical'] == ans['physical']
        if model.codec == 'band':
            assert full == ans
        src = ans['source']
        emit(dict(**case, cid=cid, truth=classify(labels[cid]), ref=labels[cid],
                  query_ns=ns, source_tick=src['tick'] if src else None,
                  source_pixel=src['pixel'] if src else None,
                  reference_action=full['decision'], reference_missing=full['missing'],
                  **{k: ans[k] for k in ('physical', 'decision', 'gap', 'missing',
                                          'required', 'reason', 'sufficient')}))
    for cid in reversed(queries):
        assert answers[cid] == model.query(cid, queries[cid])
    assert model.snapshot().digest() == before


def run(out, emit, log):
    save(out/'config.json', dict(arms=ARMS, seeds=SEEDS, budgets=BUDGETS, weights=None,
                                 frequency=5, executed_candidates=0))
    inputs = []
    for seed in SEEDS:
        print('layout', seed, flush=True)
        for panel in ('aligned', 'off'):
            pair, command, queries = generate(seed, panel)
            for world, (frames, labels, meta) in pair.items():
                inputs.append(meta)
                refs = {k: reference(frames, command, k) for k in (False, True)}
                for budget, slots in BUDGETS.items():
                    shared = {}
                    for arm, (_, surface, fixed) in ARMS.items():
                        case = dict(seed=seed, panel=panel, world=world, budget=budget, arm=arm)
                        model, hashes = replay(frames, command, slots, case, log, refs)
                        assert shared.setdefault((surface, fixed), hashes) == hashes
                        score(model, queries, labels, refs[fixed][-1], case, emit)
                assert meta['frames'] == list(map(fingerprint, frames))
    save(out/'inputs.json', inputs)


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('assertions required')
    out = Path(sys.argv[1])
    with (out/'results.csv').open('x') as f, (out/'events.csv').open('x') as g:
        run(out, stream(f), stream(g))
    print('RSS KiB including audit', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
