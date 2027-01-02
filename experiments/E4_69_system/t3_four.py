"""C59. Exchange one paid ray before asking for a cross-time proof."""
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np

from . import permit as p
from .window import checked, require, write

PINS = {
    'e469bridge1': ('db15d21f04f77eae3651288fe9492d672d10d0eed999b61656aaef9648819bd6',
                    'c25c557736a80005fa9aeefcb4f3164115a0098c779e5eb5c16354ba5abd468c'),
    'e469wider1': ('ac70748ab834074789c1e7c5da28d370c8b98929715aad49dabe79138ad5c075',
                   '6aa80dbed8a0d5d7a08d6ac386fe78b3080c37701b0342f553adfd316586f54b')
}


def evidence(receipts, scene, r, row):
    values = {}
    for schedules, log in receipts:
        s = schedules[r]
        require(all(s[key] == row[key] for key in ('q','key','tile','risk')), 'registration')
        for name, cols in s['orders'].items():
            order = log[scene][name][r]['paid'][0]
            require(order['cols'] == cols and order['q'] == row['q']
                    and order['t'] == row['q']-.125, 'first clock')
            for col, z in zip(cols, order['z'], strict=True):
                require(values.setdefault(col,z) == z, 'repeated depth mismatch')
    return values


def run(out, folder, fresh, parent, archive):
    start, plan, jobs, states = p.bridge.prepare(folder, fresh)
    proposals = p.bridge.proposals(parent, start, plan['rows'], states)
    receipts = []
    for name, (s, r) in PINS.items():
        src = archive/name
        schedule = json.loads(checked((src/'schedule.json').read_bytes(), s))
        replay = json.loads(checked((src/'replay.json').read_bytes(), r))
        require(len(schedule)==len(proposals)==189, 'schedule')
        receipts.append((schedule,replay))
    require(receipts[0][0] == proposals, 'C22 plan')
    rows = []
    for scene in p.sim.BRANCHES:
        for r, row in enumerate(proposals):
            if row['q'] >= .75:
                continue
            lookup = evidence(receipts, scene, r, row)
            arms = {}
            for name in ('near', *p.bridge.READERS):
                tile = None if name == 'near' else row['tile'][name]
                cols = p.bridge.select(states[r][4], False, 0., tile)
                require(len(set(cols)) == 4 and cols[:3].tolist()==row['orders']['four'][:3], 'cost')
                if not set(cols) <= lookup.keys():
                    arms[name] = dict(cols=cols.tolist(), missing=sorted(set(cols.tolist())-lookup.keys()))
                    continue
                z = np.array([lookup[c] for c in cols])
                base = p.c.infer(jobs[r], cols, z)
                single, tag = p.arc.f.combine(base, 'gentle')
                paired, confirmed = p.arc.update(base, p.arc.revisit(base,jobs[r],cols,z), 'gentle')
                require(single == 'UNKNOWN' or paired == single, 'retained proof')
                arms[name] = dict(cols=cols.tolist(), single=single, paired=paired,
                                  tag=bool(tag), confirmed=bool(confirmed))
            rows.append(dict(scene=scene, key=row['key'], q=row['q'], arms=arms))
        print(scene, len(rows), flush=True)
    require(len(rows) == 912, 'panel')
    write(out/'proofs.json', rows)


def grade(out, src, archive):
    data = checked((archive/'e469bridge1/cases.csv').read_bytes(),
                   'caec30c5c82489560ed674c0a596c012268bc8af2defe54d9a39161a67c53312')
    labels = {(x['scene'],int(x['history']),int(x['side']),int(x['prefix'])):x['truth']
              for x in csv.DictReader(io.StringIO(data.decode())) if x['mode']=='c21'}
    rows = json.loads((src/'proofs.json').read_bytes())
    require(len(labels)==1134 and len({(x['scene'],*x['key']) for x in rows})==912, 'keys')
    for row in rows:
        y = row['truth'] = labels[(row['scene'], *row['key'])]
        for arm in row['arms'].values():
            if 'missing' in arm:
                continue
            for mode, flag in [('single','tag'), ('paired','confirmed')]:
                require(arm[mode] in ('UNKNOWN', 'REJECT' if y=='PENETRATION' else 'PASS')
                        and (not arm[flag] or y=='CONTACT'), 'unsafe response')
    write(out/'four.json', rows)


if __name__ == '__main__':
    if sys.argv[1] == 'score':
        grade(*map(Path, sys.argv[2:]))
    else:
        run(*map(Path, sys.argv[1:]))

