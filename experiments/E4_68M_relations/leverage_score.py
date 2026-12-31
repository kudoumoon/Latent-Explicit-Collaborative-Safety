"""M29a. OUT FROZEN OWNER. Offline outcomes only."""
import json
from pathlib import Path
import sys

import numpy as np

from . import leverage as lev


def edits(z, arm):
    def alert(name):
        return z[arm+'_face'] | (z[arm+'_'+name] >= .5)
    base = alert('base')
    affected = {k: base & ~alert(k) for k in ('lo1', 'lo4', 'loall')}
    return dict(base=base, **affected, raise_one=alert('hi') & ~base)


def describe(ids, truth, stage):
    y, c = truth['y'], truth['contact']
    labels = dict(danger=y, contact=c, free=~(y | c))
    def summary(mask):
        total = {}
        for key, value in labels.items():
            ok = mask & value
            total[key] = dict(original=ids[ok[:, 0]].tolist(), expanded=int(ok[:, 1:].sum()),
                              expanded_groups=int(np.unique(truth['component'][ok[:, 1:].any(1)]).size))
        return total
    return {k: summary(v) for k, v in stage.items()}


def main(out, frozen, owner):
    key = lev.pinned(out, frozen)
    meta = json.loads((frozen/'done.json').read_bytes())
    lev.check(meta['model'] == lev.fs.PINS['model'] and meta['fit'] == lev.fs.PINS['fit']
              and meta['script'] == lev.digest(Path(lev.__file__)), 'pipeline identity')
    with lev.load(out, frozen, key) as z, lev.load(out, owner, lev.OWNER) as target:
        ids = z['ids']
        lev.check(np.array_equal(ids, target['ids']), 'history order')
        arms = {a: describe(ids, target, edits(z, a)) for a in lev.ARMS}
        lev.check(np.array_equal(~(edits(z, 'hy')['base'] | edits(z, 'geometry')['base']),
                                 target['quiet']), 'M24 reproduction')
    lev.seal(out, script=lev.digest(Path(__file__)), frozen=key, owner=lev.OWNER,
             results=arms, scope='Removing point contributions or setting one identity to one. '
             'Sensitivity only. Independent ideal edits per action, no physical returns.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
