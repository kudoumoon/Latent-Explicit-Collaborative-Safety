"""P0 main locked training. Keep both transfer directions separate."""
import json
from pathlib import Path
import sys

import numpy as np

from .residential import fit, require


def camera(x, roster, axes, order):
    require(len(roster) == len(order) == len(x['path']) == len(axes['axis']), 'count')
    axis = axes['axis']
    for i, row in enumerate(roster):
        require(order[i] == [row['history'],row['digest'],row['roles']], 'camera join')
        key = 'path' if row['protocol'] == 'mechanism' else 'pose'
        require(np.allclose(x[key][i], axes[str(i)], atol=1e-5, rtol=1e-5), 'axis join '+str(i))
        require(np.allclose(axis[i]@axis[i].T, np.eye(3), atol=1e-5), 'invalid basis')
    x['up'] = axis[:,2]
    x['path'] = np.einsum('hatj,hjk->hatk', x['path'], axis[:,:2])
    return x


def locks(rows):
    keys = sorted(set(r['lock'] for r in rows))
    require(len(keys) == 2, 'locks')
    for j in range(5):
        a,b = [{r['groups'][j] for r in rows if r['lock']==key} for key in keys]
        require(not a.intersection(b) and '' not in a|b, 'shared history factor '+str(j))
    return np.array([keys.index(r['lock']) for r in rows])


def run(out, raw, calibration):
    roster = json.loads((raw/'manager.json').read_bytes())
    order = json.loads((calibration/'order.json').read_bytes())
    with np.load(raw/'samples.npz') as x, np.load(calibration/'axes.npz') as axes:
        data = camera(dict(x), roster, axes, order)
    folds = locks(roster)
    target = np.array([r['y'] for r in roster])
    require(target.shape == (336,2) and (target.sum(1)==1).all()
            and np.bincount(folds).tolist() == [10,326], 'main split')
    print('cross checked',len(folds),'camera histories')
    fit(out,data,target,folds)


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
