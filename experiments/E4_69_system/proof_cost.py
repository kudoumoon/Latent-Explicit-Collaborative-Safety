"""C26. Single-request allocations and separate batch comparisons on frozen traces."""
import json
import sys
from pathlib import Path

import numpy as np

from .bridge import PARENT, seg, d, require
from .window import checked, write


def allocations(p, early, tie):
    result = {}
    for name, scores in p.items():
        value = np.asarray(scores)
        require(value.shape == early.shape and np.all((value >= 0) & (value <= 1)), name)
        for reverse in (False, True):
            mode = 'reverse' if reverse else 'normal'
            large = (value >= .5) != reverse
            result[name+'_'+mode] = (large | ~early).tolist()
            if name == 'old':
                continue
            rank = np.lexsort((tie, value if not reverse else -value))
            take = rank[early[rank]][:early.sum()//2]
            result[name+'_batch_'+mode] = (~np.isin(np.arange(len(rank)), take)).tolist()
    result.update(four=(~early).tolist(), eight=[True]*len(early))
    return result


def decide(p, state):
    require(state in ('REJECT','PASS','UNKNOWN'), 'state')
    if state == 'UNKNOWN':
        return p
    return float(state == 'REJECT')


def screen(scores, truth, keys):
    x = np.asarray(scores)
    y = np.asarray(truth)
    alert = x >= .5
    danger = y == 'PENETRATION'
    group = np.asarray(keys)[:, :2]
    pairs = np.all(group[:, None] == group, axis=2) & danger[:, None] & ~danger
    delta = (x[:, None]-x)[pairs]
    return dict(miss=int((~alert & danger).sum()), free_fp=int((alert & (y=='FREE')).sum()),
                contact_fp=int((alert & (y=='CONTACT')).sum()), pairs=len(delta),
                win=int((delta > 0).sum()), tie=int((delta == 0).sum()))


def execute(out, source, parent):
    plans = json.loads(checked((source/'schedule.json').read_bytes(),
        'ac70748ab834074789c1e7c5da28d370c8b98929715aad49dabe79138ad5c075'))
    keys = [r['key'] for r in plans]
    require(len(keys)==len(set(map(tuple, keys)))==189, 'requests')
    obs = seg.replay.load(parent, PARENT, 'observed', ('old',))
    p = {k:[r['risk'][k] for r in plans] for k in plans[0]['risk']}
    p['old'] = [int(obs['old'][i,s,:,j].max() > 0) for i,s,j in keys]
    early = np.array([r['q']<.75 for r in plans])
    assignments = allocations(p, early, np.random.default_rng(6926).permutation(len(keys)))
    write(out/'assigned.json', dict(large=assignments, scores=p, keys=keys))
    logs = json.loads(checked((source/'replay.json').read_bytes(),
        '6aa80dbed8a0d5d7a08d6ac386fe78b3080c37701b0342f553adfd316586f54b'))
    import csv
    rows = list(csv.DictReader(checked((source/'cases.csv').read_bytes(),
        'bf16d22bb57a8fa2e30bea4a7e163d2cf6d68776c891db37d50aac0ffe57b5ff').decode().splitlines()))
    result = {}
    for scene, entries in logs.items():
        ref = [r for r in rows if r['scene']==scene and r['mode']=='eight']
        require([[int(r[k]) for k in ('history','side','prefix')] for r in ref]==keys, 'order')
        y = [r['truth'] for r in ref]
        result[scene] = {}
        for name, use_large in assignments.items():
            selected = [entries['eight' if ok else 'four'][i]['trace']
                        for i, ok in enumerate(use_large)]
            first = [t[0]['state'] for t in selected]
            final = [t[-1]['state'] for t in selected]
            worse = [i for i, (r, t) in enumerate(zip(ref, selected, strict=True))
                     if (r['status']!='UNKNOWN' and r['status']!=t[-1]['state'])
                     or int(r['contact'])>t[-1]['contact'] or float(r['q'])<t[-1]['q']]
            pay = [sum(r['count'] for r in t) for t in selected]
            check = d.table(np.array(y), np.array(final))
            require(max(pay)<=64 and not any(check[k] for k in (
                'FREE_REJECT','CONTACT_REJECT','PENETRATION_PASS')), 'safety')
            modes = p if name in ('four','eight') else [name.rsplit('_', 1)[0].removesuffix('_batch')]
            report = {}
            for field in modes:
                initial = p[field]
                def after(status):
                    return screen([decide(v,s) for v,s in zip(initial,status,strict=True)],y,keys)
                report[field] = dict(before=screen(initial,y,keys), first=after(first), final=after(final))
            result[scene][name] = dict(first_paid=sum(t[0]['count'] for t in selected),
                paid=sum(pay), counts=check, first_pending=first.count('UNKNOWN'),
                worse=worse, alarms=report)
    write(out/'summary.json', result)


if __name__ == '__main__':
    execute(*map(Path, sys.argv[1:]))
