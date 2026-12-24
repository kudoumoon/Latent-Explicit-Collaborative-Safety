"""Check the group reductions. Supply the authorized run to verify saved row predictions."""
import json
from pathlib import Path
import sys

import numpy as np


def verify(ok):
    if not ok:
        raise ValueError("inconsistent results")


def main(folder=None):
    s = json.loads(Path(__file__).with_name("summary.json").read_bytes())
    r = s['relation']
    verify(np.isclose(r['normalized']['C']-r['normalized']['CP'],
                      np.mean(r['gains']['C']['effects'])))
    if folder:
        with np.load(Path(folder)/'predicted.npz', allow_pickle=False) as f:
            verify(f['target'].shape == (82, 8192))
            for name in ('C', 'CP', 'CG', 'interaction', 'wrongP', 'wrongH'):
                verify(np.isfinite(f[name]).all())
    for name in ('relation', 'early', 'now', 'forward', 'risk'):
        table = s[name]
        print(name, table['groups'], len(table['mse']))
        if not folder:
            continue
        with np.load(Path(folder)/(name+'.npz'), allow_pickle=False) as f:
            g = f['groups']
            m = ~f['train'] if name != 'relation' else np.ones(len(g), bool)
            verify(set(g[m]).isdisjoint(g[~m]))
            for key, v in table['mse'].items():
                y = f[key]
                if name == 'risk':
                    y = np.clip(y, 0, 1)
                err = np.square(y-f['target'])
                means = [err[g == u].mean() for u in np.unique(g[m])]
                verify(len(means) == table['groups'][1] and abs(np.mean(means)-v) < 1e-10)
    print("verified")


if __name__ == '__main__':
    main(*sys.argv[1:])
