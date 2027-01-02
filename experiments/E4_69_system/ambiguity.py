"""C27. Observable histories, conditional pairs and forced-binary error floor."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from .window import checked, write
from .bridge import READERS, PARENT, seg, d, require


def floor(y, receipts):
    counts = defaultdict(lambda: [0, 0])
    for label, key in zip(y, receipts, strict=True):
        counts[key][int(label)] += 1
    return sum(min(x) for x in counts.values()), any(min(x) > 0 for x in counts.values())


def compare(scores, pairs):
    delta = scores[pairs[0]] - scores[pairs[1]]
    return dict(n=len(delta), win=int((delta > 0).sum()), tie=int((delta == 0).sum()),
                both=int(((scores[pairs[0]] >= .5) & (scores[pairs[1]] < .5)).sum()))


def masks(keys):
    i, side, length = keys.T
    def same(x):
        return x[:, None] == x
    return dict(direction=same(i) & same(length) & ~same(side),
                history=same(i//9) & ~same(i) & same(side) & same(length),
                length=same(i) & same(side) & ~same(length))


def analyze(y, states, scores, keys):
    hazard = y == 'PENETRATION'
    pairs = {name: np.where(mask & hazard[:,None] & ~hazard)
             for name, mask in masks(keys).items()}
    answer = {}
    for name, p in scores.items():
        table = {}
        for step, state in states.items():
            x = np.where(state=='UNKNOWN', p, (state=='REJECT').astype(float))
            table[step] = dict(brier=float(np.mean((x-hazard)**2)), miss=int(((x < .5) & hazard).sum()),
                               free_fp=int(((x >= .5) & (y=='FREE')).sum()),
                               contact_fp=int(((x >= .5) & (y=='CONTACT')).sum()),
                               comparisons={k:compare(x, v) for k,v in pairs.items()})
        answer[name] = table
    return answer


def execute(out, folder, source, parent):
    from . import delayed_scene as sim
    init = seg.replay.load(folder, d.B1, 'start', ('initial',))['initial'].ravel()
    keys = np.array(list(np.ndindex(108,2,3)))
    pending = init == 'UNKNOWN'
    require(len(init) == 648 and pending.sum() == 189, 'cohort')
    raw = seg.replay.load(parent, PARENT, 'requests', [k+'_risk' for k in READERS])
    scores = {k: raw[k+'_risk'].ravel() for k in READERS}
    scores['constant'] = np.full(len(init), .5)
    logs = json.loads(checked((source/'replay.json').read_bytes(),
        '6aa80dbed8a0d5d7a08d6ac386fe78b3080c37701b0342f553adfd316586f54b'))
    rows = list(csv.DictReader(checked((source/'cases.csv').read_bytes(),
        'bf16d22bb57a8fa2e30bea4a7e163d2cf6d68776c891db37d50aac0ffe57b5ff').decode().splitlines()))
    output, truths, evidence = {}, [], []
    for scene in sim.BRANCHES:
        labels = d.labels(np.array([sim.gap(int(i), scene, int(s), int(j)) for i,s,j in keys]))
        ref = [r for r in rows if r['scene']==scene and r['mode']=='eight']
        require(np.array_equal(keys[pending], [[int(r[k]) for k in ('history','side','prefix')]
                                               for r in ref]) and
                np.array_equal(labels[pending], [r['truth'] for r in ref]), 'cohort join')
        traces = logs[scene]['eight']
        states = dict(raw=np.full(init.shape,'UNKNOWN'), departure=init)
        for name, j in [('first',0),('final',-1)]:
            x = init.copy()
            x[pending] = [entry['trace'][j]['state'] for entry in traces]
            states[name] = x
        require(np.array_equal(states['final'][pending], [r['status'] for r in ref]), 'verdict')
        require(not np.any((init=='PASS') & (labels=='PENETRATION')) and
                not np.any((init=='REJECT') & (labels!='PENETRATION')), 'fixed state')
        evidence.append([entry['paid'] for entry in traces])
        truths.append(labels == 'PENETRATION')
        output[scene] = {}
        for name, idx in [('all', np.ones_like(pending)), ('unresolved',pending)]:
            output[scene][name] = analyze(labels[idx], {k:v[idx] for k,v in states.items()},
                                          {k:v[idx] for k,v in scores.items()}, keys[idx])
    y = np.stack(truths)
    require(not np.ptp(y.astype(int),axis=0)[~pending].any(), 'outside variation')
    limits = {}
    for stage, n in [('departure',0), ('first',1), ('final',None)]:
        grouped = []
        for j, vector in enumerate(y[:,pending].T):
            fingerprints = [json.dumps(r[j][:n], sort_keys=True) for r in evidence]
            grouped.append(floor(vector, fingerprints))
        limits[stage] = dict(forced_errors=sum(r[0] for r in grouped),
                             conflicting_keys=sum(r[1] for r in grouped))
    write(out/'summary.json', dict(limits=limits, panels=output))


if __name__ == '__main__':
    execute(*map(Path, sys.argv[1:]))
