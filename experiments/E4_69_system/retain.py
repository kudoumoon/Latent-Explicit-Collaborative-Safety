"""C31. Retain paid observations only after the final scan has been authorized."""
from collections import Counter
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np

from wms import renew
from wms.spatial import EPS
from .bridge import d, prepare, require, seg
from .window import checked, write


PINS = {
    'schedule.json': 'ac70748ab834074789c1e7c5da28d370c8b98929715aad49dabe79138ad5c075',
    'replay.json': '6aa80dbed8a0d5d7a08d6ac386fe78b3080c37701b0342f553adfd316586f54b',
    'cases.csv': 'bf16d22bb57a8fa2e30bea4a7e163d2cf6d68776c891db37d50aac0ffe57b5ff',
}


def angular_subset(angles, ids):
    ordered = ids[np.argsort(angles[ids], kind='stable')]
    return ordered[np.rint(np.linspace(0, len(ids)-1, 8)).astype(int)]


def allocate(first, second, tiles):
    """Local indices into paid packets. Third measurement is not an argument."""
    cols = np.array(second['cols'])
    z = np.array(second['z'])
    require(cols.shape == z.shape == (24,) and len(np.unique(cols)) == 24
            and np.array_equal(cols[:8], first['cols']) and np.isfinite(z).all(),
            'first and second scan alignment')
    angle = d.THETA[cols]
    ids = np.arange(24)
    near = ids[z < 2.]
    chord = (angular_subset(angle, near) if len(near) > 8 else
             np.r_[near, ids[z >= 2.][:8-len(near)]])
    all8 = list(range(8))
    all4 = list(range(4))
    plans = dict(full=[all8, ids.tolist()], second=[[], ids.tolist()], none=[[], []],
                 first8=[all8, []], near8=[[], all8], mixed8=[all4, all4],
                 spread8=[[], angular_subset(angle, ids).tolist()], chord8=[[], chord.tolist()])
    for name in ('E', 'H', 'opposite_H'):
        k = tiles[name]
        require(0 <= k < 26*15, 'history address')
        pixel = 32*(k % 26)+15.5
        bearing = np.arctan((pixel-seg.d.K[0, 2])/seg.d.K[0, 0])
        ranks = np.argsort(abs(angle-bearing), kind='stable')
        plans[name+'8'] = [[], ranks[:8].tolist()]
    return plans


def compact(paid, indices):
    kept = []
    for packet, take in zip(paid, indices, strict=True):
        if not take:
            continue
        cols = np.asarray(packet['cols'])[take]
        z = np.asarray(packet['z'])[take]
        require(len(cols) == len(np.unique(cols)) and z.shape == cols.shape
                and np.isfinite(z).all() and (z > 0).all(), 'invalid scan')
        kept.append((packet['t'], cols, z))
    return kept


def aligned(last, memory):
    """Use only the already paid final columns matching retained history."""
    require(memory and all(np.array_equal(x[1], memory[0][1]) for x in memory),
            'incompatible retained addresses')
    t, cols, z = last
    lookup = {int(c): j for j, c in enumerate(cols)}
    keep = memory[0][1]
    require(all(int(c) in lookup for c in keep), 'unpaid column')
    return t, keep, z[[lookup[int(c)] for c in keep]]


def certify(state, memory, current, q):
    _, length, axis, past, _, cover = state
    scans = [(0., past)]
    column_sets = {}
    for t, cols, z in [*memory, current]:
        require(np.array_equal(cols, column_sets.setdefault(len(cols), cols)),
                'equal-length scans must have the same ordered addresses')
        theta = d.THETA[cols]
        scans.append((t, renew.CAMERA+z[:, None]*np.c_[np.sin(theta), np.cos(theta)]))
    proof = renew.certify(scans, axis, length, q, None, *cover[q, None],
                          seg.expiry.HALF, bounded_stop=True)
    return dict(state=proof['state'], contact=proof['contact'], live=proof['live'],
                intervals=len(proof['intervals']))


def dependency(results):
    state = results['full']['state']
    if state == 'UNKNOWN':
        return 'unresolved'
    lost = [results[k]['state'] != state for k in ('second', 'first8')]
    if any(lost):
        return 'both_needed' if all(lost) else 'first_needed' if lost[0] else 'second_needed'
    return 'substitutes' if results['none']['state'] != state else 'neither_needed'


def freeze(schedule, logs, states):
    tasks = []
    for scene, modes in logs.items():
        for j, item in enumerate(modes['eight']):
            trace, paid = item['trace'], item['paid']
            require(len(trace) == len(paid) and 1 <= len(trace) <= 3, 'attempt count')
            if len(trace) < 3:
                continue
            order = states[j][4]
            for i, (step, packet) in enumerate(zip(trace, paid, strict=True)):
                n = (8,24,24)[i]
                require(step['count'] == n and np.array_equal(packet['cols'], order[:n])
                        and step['q'] == packet['q'] and step['t'] == packet['t']
                        and (not i or trace[i-1]['q'] < step['t'])
                        and step['t'] < step['q'] <= .75 and not step['forced']
                        and step['ms'] <= 1000*(step['q']-step['t']), 'C24 timing')
                if i < 2:
                    require(step['more'] and step['state'] == 'UNKNOWN'
                            and step['next_q'] == trace[i+1]['q'], 'brake authority')
            tasks.append(dict(scene=scene, row=j, key=schedule[j]['key'],
                              source_cols=[r['cols'] for r in paid[:2]],
                              plans=allocate(*paid[:2], schedule[j]['tile'])))
    require(len(tasks)==177, 'third scans')
    return tasks


def replay(tasks, logs, states):
    results = []
    for task in tasks:
        j = task['row']
        record = logs[task['scene']]['eight'][j]
        paid = record['paid']
        q = paid[2]['q']
        last, = compact([paid[2]], [list(range(24))])
        outcomes = {}
        for mode, indices in task['plans'].items():
            history = compact(paid[:2], indices)
            count = sum(len(x[1]) for x in history)
            require(count == dict(full=32, second=24, none=0).get(mode, 8), 'memory cap')
            outcomes[mode] = certify(states[j], history, last, q)
            if count == 8:
                selected = aligned(last, history)
                outcomes[mode+'_aligned'] = certify(states[j], history, selected, q)
        results.append(outcomes)
    return results


def run(out, folder, fresh, source):
    def read(name):
        return checked((source/name).read_bytes(), PINS[name])
    _, plan, _, states = prepare(folder, fresh)
    schedule = json.loads(read('schedule.json'))
    require(np.array_equal([r['key'] for r in schedule], plan['rows']), 'departure keys')
    logs = json.loads(read('replay.json'))
    tasks = freeze(schedule, logs, states)
    write(out/'retain.json', tasks)
    results = replay(tasks, logs, states)
    write(out/'proofs.json', results)
    rows = list(csv.DictReader(io.StringIO(read('cases.csv').decode())))
    reference = {(r['scene'], int(r['history']), int(r['side']), int(r['prefix'])):r
                 for r in rows if r['mode']=='eight'}
    require(len(reference)==6*189, 'C24 records')
    counts, dependence, ledger = {}, Counter(), []
    for task, arms in zip(tasks, results, strict=True):
        scene = task['scene']
        orig = reference[(scene, *task['key'])]
        truth = orig['truth']
        require(float(orig['q'])==.75 and int(orig['paid'])==56 and float(orig['brake'])>=-EPS
                and arms['full']['state']==orig['status']
                and arms['full']['contact']==bool(int(orig['contact'])), 'full certificate')
        dep = dependency(arms)
        dependence[dep] += 1
        for mode, r in arms.items():
            state = r['state']
            require(not (state=='REJECT' and truth!='PENETRATION')
                    and not (state=='PASS' and truth=='PENETRATION')
                    and not (r['contact'] and truth!='CONTACT'), 'invalid verdict')
            n = dict(full=32, second=24, none=0).get(mode, 8)
            delta = dict(lost=int(orig['status']!='UNKNOWN' and state=='UNKNOWN'),
                         gained=int(orig['status']=='UNKNOWN' and state!='UNKNOWN'),
                         lost_contact=int(int(orig['contact']) and not r['contact']))
            c = counts.setdefault(mode, Counter())
            c[truth+'_'+state] += 1
            c.update(dict(requests=1, paid=56, kept=n, confirmed=int(r['contact']), **delta))
            i, side, prefix = task['key']
            ledger.append(dict(scene=scene, history=i, side=side, prefix=prefix, mode=mode,
                               truth=truth, baseline=orig['status'], state=state, dependency=dep,
                               contact=int(r['contact']), kept=n, paid=56, **delta))
    d.save_csv(out/'cases.csv', ledger)
    write(out/'summary.json', dict(original_paid=177*56, dependency=dependence, modes=counts))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
