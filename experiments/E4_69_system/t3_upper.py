"""C54 management-side scoring and full-sensor oracle, never used for orders."""
import hashlib
import json
from pathlib import Path
import sys

from .t3_home import ARMS, UNION, c, require, write


def totals(panel, policies=ARMS):
    result = {}
    for m in policies:
        pairs = [(r['i'], r['truth'], r['arms'][m]) for r in panel]
        def which(truth, field):
            return [i for i, y, a in pairs if y == truth and a[field]]
        result[m] = dict(timely=which('BLOCK', 'timely'), warned=which('BLOCK', 'tick'),
                         false=which('FREE', 'tick'), columns=sum(a['columns'] for _, _, a in pairs),
                         calls=sum(a['calls'] for _, _, a in pairs),
                         false_cost=sum(a['columns'] for _, y, a in pairs if y=='FREE' and a['tick']))
    return result


def run(out, root, bank, sealed, policies=ARMS):
    orders = json.loads((sealed/'orders.json').read_bytes())
    ref = json.loads(Path('docs/goal/E4_69/results/c53/trace.json').read_bytes())
    panel = []
    for i, depth, poses, k, motion, _, note in c.series(root, bank):
        rows = [r for r in orders if r['i']==i]
        if not rows:
            continue
        prior, = [r for r in ref if r['i']==i]
        require(prior['truth']==note['label'] and len(rows)==len(policies)
                and {r['arm'] for r in rows}==set(policies), 'panel mismatch')
        wide = [None] + [c.physical(depth[t], list(range(624)), k, poses[t],
                                  poses[0,:3,3], motion) for t in range(1, 18)]
        possible = [t for t in range(2,18) if c.paired(wide[t-1], wide[t], t)]
        timely = [t for t in possible if t+4 in note['issue']]
        arms = {}
        for r in rows:
            arm, steps = r['arm'], r['steps']
            for t, s in enumerate(steps, 1):
                cols = s['cols']
                require(t==s['t'] and len(cols)==len(set(cols)) and 32<=len(cols)<=64
                        and s['depth_sha']==hashlib.sha256(depth[t][:,cols].tobytes()).hexdigest(),
                        'unpaid observation')
                require((s['action']=='WARN')==bool(s['hit']) and (not s['hit'] or t==len(steps)),
                        'stop rule')
            tick = len(steps) if steps[-1]['hit'] else None
            require(tick in possible if tick else len(steps)==17, 'full sensor bound')
            if arm.startswith('full_'):
                name = dict(H='HH', G='GG', S='spread')[arm[-1]]
                require(prior['detail'][name]['physical_tick']==tick, 'frozen alarm')
            arms[arm] = dict(tick=tick, timely=tick in timely, calls=len(steps),
                             columns=sum(len(s['cols']) for s in steps),
                             widths=[len(s['cols']) for s in steps],
                             revisits=sum(s['aim'] is not None for s in steps))
        panel.append(dict(i=i, truth=note['label'], full_pairs=possible, full_timely=timely, arms=arms))
        print('full-width bound', i, flush=True)
    require(len(panel)==16 and len(orders)==16*len(policies), 'development requests')
    write(out/'panel.json', panel)
    write(out/'totals.json', totals(panel, policies))


if __name__ == '__main__':
    if sys.argv[1] == 'union':
        run(*map(Path, sys.argv[2:]), policies=UNION)
    else:
        run(*map(Path, sys.argv[1:]))
