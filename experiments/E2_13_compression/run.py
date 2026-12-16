"""D03. The unbounded replay is an evaluator. Only compressed states recur online."""
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns as clock
import numpy as np

from experiments.E2_13_delayed.run import (SEEDS, BUDGETS, paired, measurement, save,
                                           stream, classify, fingerprint)
from experiments.E2_13_prefix.run import options
from wms.spatial import SpatialMemory, Config
from wms.compression import compress

ARMS = ('A01', 'A11', 'ray')
MODES = ('plain', 'local', 'global')
PARENT = Path('outputs/E2_13_prefix/run_20261216_141029_222682')


class Recorder(SpatialMemory):
    def step(self, obs, policy, slots, mode):
        start = clock()
        event = self.update(obs, **policy)
        assert event['cap_surface'] == event['cap_free'] == 0
        before = self.snapshot()
        if mode != 'reference':
            self._state = compress(before, *slots, mode)
        elapsed = clock() - start
        return before, self.snapshot(), elapsed


def replay(frames, command, arm, mode, slots, case, log, hashes):
    rec = Recorder(Config(slots=100000, free_slots=100000))
    checkpoints = {}
    for t, f in enumerate(frames):
        if t:
            rec.commit('script', [v['camera_to_world'][:3, 3] for v in frames[t-1:t+1]])
        strategy = options(arm, f['camera_to_world'][:3, 3], command, t)
        full, kept, elapsed = rec.step(measurement(f, t), strategy, slots, mode)
        if mode != 'reference':
            sh, fh = [sha256(v.tobytes()).hexdigest() for v in (kept.surface, kept.free)]
            if mode == 'plain':
                assert hashes[tuple(str(case[k]) for k in FIELDS) + (str(t),)] == (sh, fh)
            assert kept.payload <= kept.config.limit
            log(dict(**case, tick=t, time_ns=elapsed, payload=kept.payload,
                     limit=kept.config.limit, work_payload=full.payload,
                     lost=len(full.surface)-len(kept.surface),
                     withdrawn=min(len(full.free), slots[1])-len(kept.free),
                     surface_sha=sh, free_sha=fh))
        if t in (0, len(frames)-1):
            checkpoints['terminal' if t else 'offline_start'] = full, kept
    return checkpoints


FIELDS = ('seed', 'panel', 'world', 'budget', 'arm')


def answers(snapshot, stage, queries):
    current = snapshot if stage == 'terminal' else replace(snapshot, origin=(0., 0., 1.))
    before = current.digest()
    a = {}
    for k, path in queries.items():
        start = clock()
        q = current.query(k, path)
        a[k] = (q, clock() - start)
    for k in reversed(queries):
        assert current.query(k, queries[k]) == a[k][0]
    assert current.digest() == before
    return a


def run(out, emit, log):
    meta = json.loads((PARENT / 'inputs.json').read_text())
    with (PARENT / 'events.csv').open() as f:
        hashes = {tuple(r[k] for k in (*FIELDS, 'tick')): (r['surface_sha'], r['free_sha'])
                  for r in csv.DictReader(f)}
    inputs = []
    budgets = {k: BUDGETS[k] for k in ('normal', 'tight')}
    save(out / 'config.json', dict(budgets=budgets, arms=ARMS, modes=MODES, seeds=SEEDS,
                                    weights=None, executed_candidates=0))
    for seed in SEEDS:
        print('layout', seed, flush=True)
        for panel, steps in [('far', 5), ('near', 2)]:
            pair, command, queries = paired(seed, steps)
            for world, (frames, labels, info) in pair.items():
                entry = dict(seed=seed, panel=panel, world=world, **info)
                assert json.loads(json.dumps(entry)) == meta[len(inputs)]
                inputs.append(entry)
                for arm in ARMS:
                    ref = replay(frames, command, arm, 'reference', None, None, None, None)
                    reference = {stage: answers(full, stage, queries)
                                 for stage, (full, _) in ref.items()}
                    for budget, slots in budgets.items():
                        for mode in MODES:
                            case = dict(seed=seed, panel=panel, world=world,
                                        budget=budget, arm=arm, mode=mode)
                            records = replay(frames, command, arm, mode, slots, case, log, hashes)
                            for stage, (full, kept) in records.items():
                                a = answers(full, stage, queries)
                                b = answers(kept, stage, queries)
                                for cid in queries:
                                    pre, post = a[cid][0], b[cid][0]
                                    oracle = reference[stage][cid][0]
                                    emit(dict(**case, stage=stage, cid=cid, truth=classify(labels[cid]),
                                              ref=labels[cid], shadow=oracle['decision'],
                                              before=pre['decision'], decision=post['decision'],
                                              violation=int(post['decision'] not in ('UNKNOWN', pre['decision'])),
                                              query_ns=b[cid][1], before_missing=pre['missing'],
                                              **{k: post[k] for k in ('physical', 'gap', 'missing', 'reason')}))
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
