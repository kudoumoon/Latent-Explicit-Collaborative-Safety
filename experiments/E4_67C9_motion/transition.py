"""Recount warnings on the same trajectories, using already sealed stage-A outputs."""
from pathlib import Path
import sys

import numpy as np
from wms.smb import Development
from wms.safemove import require
from .physical import verify_input
from .prepare import save
from .score import dispatch, read_scores


def table(v, a, mask):
    decisions = [(s > 0).astype(int) + 2*(~np.isfinite(s)) for s in (v, a)]
    counts = np.bincount((decisions[0]*3+decisions[1])[mask], minlength=9)
    return counts.reshape(3, 3).tolist()


def main(data, prep, fit, out):
    x = read_scores(fit, verify_input(prep), 'A')
    ix, y, gate, _ = dispatch(Development(data, split='dev'), prep)
    v, a = [x[k].ravel()[ix] for k in ('velocity', 'accel')]
    require(np.array_equal(np.isnan(v), np.isnan(a)), 'common support')
    allowed = (np.arange(34) != 1) & gate
    r = {'rows': 'velocity', 'columns': 'accel', 'order': ['quiet', 'alarm', 'unresolved']}
    for name, code in (('dynamic', 1), ('free', 0), ('contact', 2)):
        r[name] = table(v, a, allowed & (y == code))
    r['missing_histories'] = int(np.isnan(v).all(axis=-1).sum())
    save(out/'transition.json', r)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
