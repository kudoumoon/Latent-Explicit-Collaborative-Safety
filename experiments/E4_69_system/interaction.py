"""Single-query temporal contrasts. No peer action is supplied at inference."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np

from .time_pair import train, require

MODES = [left+'_'+right for left in ('raw','temporal','interaction') for right in ('single','pair')]


def transform(v, kind):
    require(v.shape[-3:] == (9,13,2) and np.isfinite(v).all(), 'uniform matrix')
    require(kind in ('raw','temporal','interaction'), 'contrast')
    if kind != 'raw':
        v = v-v.mean(axis=-3,keepdims=True)
    if kind == 'interaction':
        v = v-v.mean(axis=-2,keepdims=True)
    return v.reshape(*v.shape[:-3],-1)/3


def work(data, out):
    with np.load(data) as a:
        x,q,y = a['x'],a['q'],a['y']
    scores = {}
    for mode in MODES:
        kind, target = mode.split('_')
        xx,qq = transform(x,kind),transform(q,kind)
        require(np.array_equal(qq,np.stack([transform(v,kind) for v in q])), 'peer access')
        model,scores[mode] = train(xx,y,qq,target=='pair')
        joblib.dump(model,out/(mode+'.joblib'))
    with (out/'scores.npz').open('xb') as f:
        np.savez(f,**scores)


def run(out, raw, prior):
    from .residential import worker,archive
    from .natural_score import run as grade
    pins = next(job['sha256'] for job in json.loads(Path(
        'docs/goal/E4_69/results/c914_jobs.json').read_bytes()) if job['job']=='e469uniform1')
    old = archive(prior/'cases.npz',pins['cases.npz'])
    folds = old['fold']
    rng = np.random.default_rng(6909)
    scores = {name:np.full(2*len(folds),np.nan) for name in MODES}
    for j in range(2):
        folder = out/f'fold{j}'
        (folder/'model').mkdir(parents=True)
        p = f'fold{j}/data.npz'
        a = archive(prior/p,pins[p])
        tr = rng.permutation(np.flatnonzero(folds!=j))
        ii = rng.permutation(np.flatnonzero(np.repeat(folds==j,2)))
        require(np.array_equal(old['y'][tr],a['y']), 'training order')
        with (folder/'data.npz').open('xb') as f:
            np.savez(f,**a)
        worker(folder,'reader.interaction')
        with np.load(folder/'model/scores.npz') as pred:
            for key in MODES:
                scores[key][ii] = pred[key]
    for mode in ('pair','single'):
        require(np.allclose(old['uniform_'+mode].ravel(),scores['raw_'+mode],rtol=0,atol=1e-12),
                'C14 reproduction')
    with (out/'sealed.npz').open('xb') as f:
        np.savez(f,fold=folds,**{name:s.reshape(-1,2) for name,s in scores.items()})
    grade(out,raw,out,MODES)


if __name__ == '__main__':
    if sys.argv[1]=='/data.npz':
        work(*map(Path,sys.argv[1:]))
    else:
        run(*map(Path,sys.argv[1:]))
