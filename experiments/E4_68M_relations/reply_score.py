"""M29b. OUT UPDATE OWNER. Complete alarms and candidate-level trace."""
import json
from pathlib import Path
import sys

import numpy as np

from . import reply_update as ru
from .reply_update import check, seal, digest, lev


def tally(alert, changed, eligible, win):
    def num(x):
        return int((x & win).sum())
    return dict(total=int(win.sum()), eligible=num(eligible), before=num(alert), removed=num(changed),
                after=num(alert & ~changed))


def evaluate(u, target):
    y, c, ids = target['y'], target['contact'], target['ids']
    use = np.logical_and.reduce([u[arm+'_eligible'] for arm in lev.ARMS])
    original = np.broadcast_to(np.arange(34) == 0, y.shape)
    scopes = dict(original=original, expanded=~original, common_original=use & original,
                  common_expanded=use & ~original)
    labels = dict(danger=y, contact=c, free=~(y | c))
    report = {}
    for aid, arm in enumerate(lev.ARMS):
        eligible, base, alarm, info = (u[arm+'_'+s] for s in ('eligible', 'base', 'alarm', 'support'))
        check((alarm <= base).all() and ((base & ~alarm) <= eligible).all(), 'notification')
        trace, counts = [], {}
        for m, mode in enumerate(ru.MODES):
            for outer in range(2):
                changed = base & ~alarm[m, outer]
                tables = {}
                for scope, mask in scopes.items():
                    tables[scope] = {key: tally(base, changed, eligible, mask & v)
                                     for key, v in labels.items()}
                counts[mode+('_outer' if outer else '')] = tables
        for i, a in zip(*np.nonzero(eligible), strict=True):
            hit = (u['rows'][:, :3] == (aid, ids[i], a)).all(1)
            interactions = u['states'][:, hit]
            trace.append(dict(history=int(ids[i]), action=int(a),
                              component=int(target['component'][i]),
                              label=next(k for k, v in labels.items() if v[i, a]),
                              before=bool(base[i, a]), common=bool(use[i, a]),
                              after=alarm[:, :, i, a].astype(int).tolist(),
                              score=u[arm+'_risk'][:, :, i, a].tolist(),
                              evidence=info[:, :, i, a].tolist(),
                              sources=u['rows'][hit, 3:].tolist(),
                              signals=interactions.tolist()))
        report[arm] = dict(counts=counts, trace=trace)
    return report


def main(out, update, owner):
    pin = lev.pinned(out, update)
    meta = json.loads((update/'done.json').read_bytes())
    check(meta['script'] == digest(Path(ru.__file__)) and meta['plan'] == ru.PLAN,
          'update identity')
    with lev.load(out, update, pin) as u, lev.load(out, owner, lev.OWNER) as target:
        check(np.array_equal(u['ids'], target['ids']) and np.array_equal(
            ~(u['hy_base'] | u['geometry_base']), target['quiet']), 'M24 physical join')
        data = {k: u[k] for k in u.files}
        report = evaluate(data, target)
    seal(out, script=digest(Path(__file__)), update=pin, owner=lev.OWNER,
         modes=ru.MODES, clocks=['all', 'outer'], evidence=['removed_sites', 'aligned', 'mixed'],
         source=['site', 'slot', 'interval', 'alternate_code'],
         signals=['missing', 'mixed', 'nearer', 'aligned', 'farther'], results=report,
         scope='Frozen diagnostic edits. A correction here refers only to an alarm.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
