"""Independent arithmetic checks for published aggregate statistics and archived rows."""
import json
from pathlib import Path
import sys

import numpy as np


def verify(flag):
    if not flag:
        raise ValueError("inconsistent result")


def main(summary, directory=None):
    s = json.loads(Path(summary).read_bytes())
    verify(s['calls'] == 125 and s['sources'] == 44 and s['max_error'] <= .015)
    for task in ('early', 'first', 'now', 'origin', 'forward', 'risk'):
        table = s[task]
        scope = table['scope']
        verify(scope['eligible'] == scope['undefined'] + scope['kept'] + scope['identical_removed'])
        verify(scope['kept'] == sum(table['calls']))
        scores = table['scores']
        diff = table['differences']['base_vs_b33']
        verify(np.isclose(np.mean(diff['effects']), scores['base']-scores['base+33_hidden']))
        verify(len(diff['effects']) == table['groups'][1])
        print(task, table['calls'], table['groups'], scores['base'], scores['base+33_hidden'])
        if directory is None:
            continue
        with np.load(Path(directory)/(task+'.npz'), allow_pickle=False) as f:
            mask, g = ~f['train'], f['groups']
            dev = np.unique(g[mask])
            verify(set(dev).isdisjoint(g[~mask]))
            verify(len(dev) == table['groups'][1])
            for name, result in scores.items():
                value = f[name]
                if task == 'risk':
                    value = np.maximum(0, np.minimum(1, value))
                risks = [np.square((value-f['target'])[g == group]).mean() for group in dev]
                verify(abs(np.mean(risks)-result) < 1e-10)
    print('verified')


if __name__ == '__main__':
    main(*sys.argv[1:])
