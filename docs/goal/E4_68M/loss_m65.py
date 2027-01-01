"""Audit M65 per-component means and deletion sensitivity, scoring only."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import expit

from capacity_m65 import pin


def evaluate(path, owner):
    h = 'ed419933ebda88644e0cf64ad8e2931fb07327601afc2ba305c3113de0843d42'
    pin(owner, 'cases.npz', '21a66224681def5910f9a2bfe0397d7feb46261805984b81d244a0d58f57aec2')
    result = {}
    with np.load(owner/'cases.npz') as o:
        for name in ('predictions.npz', 'physical.npz'):
            pin(path, name, h)
            with np.load(path/name) as z:
                y = o['active_block'][z['rows']]
                comp = z['component']
                block = result[name] = {}
                for key in ('geometry', 'constant', 'motion', 'full', 'global_mean', 'shift', 'roll'):
                    s = z[key]
                    loss = np.stack([(expit(s)-y)**2, np.logaddexp(0., s)-y*s], axis=-1)
                    parts = []
                    for k in np.unique(comp):
                        m = comp == k
                        parts.append([int(k), int(m.sum()), *loss[m].mean((0, 1)).tolist(),
                                      *loss[~m].mean((0, 1)).tolist()])
                    block[key] = parts
    return result


if __name__ == '__main__':
    print(json.dumps(evaluate(*map(Path, sys.argv[1:])), separators=(',', ':')))
