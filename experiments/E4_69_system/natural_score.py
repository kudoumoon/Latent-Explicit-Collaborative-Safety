"""Offline reversal scoring. Each column fixes the physical request, not its file slot."""
import json
from pathlib import Path
import sys
import numpy as np
from .residential import MODES, require
from .natural_fit import locks
from .residential_score import metrics


def grids(records, xy, clock):
    pairs = {}
    for i, r in enumerate(records):
        if r['protocol'] == 'equal_motion':
            cells = pairs.setdefault(r['panel'], {})
            for j, role in enumerate(r['roles']):
                require(role not in cells, 'duplicate cell')
                cells[role] = (i,j)
    indices = []
    for values in pairs.values():
        require(set(values) == {'AU','BU','AV','BV'}, 'cell names')
        four = [values[k] for k in ('AU','BU','AV','BV')]
        for left,right in zip(four[:2], four[2:], strict=True):
            require(np.allclose(xy[left],xy[right],rtol=0,atol=1e-6)
                    and np.allclose(clock[left[0]], clock[right[0]],rtol=0,atol=1e-6),
                    'different physical request')
        indices.append(four)
    return np.array(indices)


def reversal(scores, labels, cells):
    ids = tuple(cells.transpose(2,0,1))
    s, y = scores[ids], labels[ids]
    require(((y[:,0] != y[:,1]) & (y[:,0] != y[:,2]) & (y[:,0] == y[:,3])).all(),
            'label reversal')
    comparisons = [(s[:,i]-s[:,j])*(y[:,i].astype(int)-y[:,j]) > 0
                   for i,j in ((0,1),(2,3),(0,2),(1,3))]
    a,b,c,d = comparisons
    return dict(groups=len(a), both_actions=int((a & b).sum()), both_histories=int((c & d).sum()),
                all_four_ranks=int((a & b & c & d).sum()))


def run(out, raw, train, modes=MODES):
    rows = json.loads((raw/'manager.json').read_bytes())
    with np.load(raw/'samples.npz') as x:
        cells = grids(rows,x['path'],x['clock'])
    require(len(cells)==113, 'full pairs')
    y = np.array([r['y'] for r in rows],bool)
    group = np.array([r['panel'] for r in rows])
    protocol = np.array([r['protocol'] for r in rows])
    keys = locks(rows)
    with np.load(train/'sealed.npz') as f:
        require(np.array_equal(keys,f['fold']), 'fold order')
        scores = {m:f[m] for m in modes}
    report = {}
    for v, key in enumerate(('primary','reverse')):
        report[key] = {}
        for task in ('all','equal_motion','mechanism'):
            here = (keys == v)
            if task != 'all':
                here &= protocol == task
            panels = np.unique(group[here])
            result = {}
            for m,s in scores.items():
                yy, ss = y[here], s[here]
                rec = metrics(yy.ravel(),np.zeros(yy.size,bool),ss.ravel(),np.full(yy.size,v))
                diff = ss[yy]-ss[~yy]
                correct = ((ss >= .5) == yy).all(axis=1)
                rec.update(same_history=int((diff>0).sum()), tied=int((diff==0).sum()),
                           histories=len(yy), panels=len(panels),
                           all_correct=sum(int(correct[group[here]==g].all()) for g in panels))
                if task=='equal_motion':
                    rec.update(reversal(s,y,cells[keys[cells[:,0,0]]==v]))
                result[m] = rec
            report[key][task] = result
    with (out/'summary.json').open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    with (out/'cases.npz').open('xb') as stream:
        np.savez(stream,y=y,cells=cells,group=group,protocol=protocol,fold=keys,**scores)


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
