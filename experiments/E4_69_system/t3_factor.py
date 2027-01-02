"""C57. Matched intervention on the preliminary proof only; no retiming."""
from pathlib import Path
import json
import sys

import numpy as np

from . import permit as p
from .window import require, write


def suffix(r):
    return [(s['t'], s['q'], s['state'], s['contact'], s['next_q'], a['cols'], a['raw'][3])
            for s, a in zip(r['trace'], r['paid'], strict=True)]


def settle(r):
    last = r['trace'][-1]
    require(not any(s['forced'] for s in r['trace']), 'expiry in matched comparison')
    return [last['state'], int(last['contact']), last['q'],
            sum(len(a['cols']) for a in r['paid']), len(r['paid'])]


def run(out, folder, fresh, source):
    _, plan, jobs, states = p.bridge.prepare(folder, fresh)
    sizes = json.loads((source/'sizes.json').read_bytes())
    require(sizes['keys'] == plan['rows'].tolist(), 'request registration')
    early = [p.pulse.earlier(job) for job in jobs]
    widths = sizes['widths']
    logs = json.loads((source/'replay.json').read_bytes())
    table = []
    for scene, arms in logs.items():
        for i, base in enumerate(arms['C24']):
            departure = settle(base)
            row = dict(scene=scene, row=i, base=departure, paired=departure, single=departure)
            full = arms['all2'][i]
            factual = settle(full)
            if widths['all2'][i]:
                bill = full['paid'][0]
                cols, z = np.asarray(bill['cols']), np.asarray(bill['raw'][3])
                require(bill['stage']==0 and len(cols)==2 and
                        np.array_equal(cols, states[i][4][:2]), 'early order')
                evidence = p.c.infer(early[i], cols, z)
                state, contact = p.arc.f.combine(evidence, 'gentle')
                single = ([*departure[:3], departure[3]+2, departure[4]+1] if state=='UNKNOWN'
                          else [state, int(contact), states[i][0], 2, 1])
                if len(full['paid']) > 1:
                    require(suffix(full)[1:]==suffix(base), 'base changed')
                row.update(paired=factual, single=single, early=state)
            else:
                require(factual==departure, 'late order')
            for arm in ('E2', 'H2', 'opposite_H2', 'all2'):
                actual = arms[arm][i]
                selected = full if widths[arm][i] else base
                require(suffix(actual)==suffix(selected) and settle(actual)==settle(selected),
                        'gate mismatch')
            require(row['base'][:3]==row['single'][:3]==row['paired'][:3], 'terminal changes')
            table.append(row)
    require(len(table)==1134, 'full cohort')
    write(out/'factor.json', table)


if __name__=='__main__':
    run(*map(Path, sys.argv[1:]))
