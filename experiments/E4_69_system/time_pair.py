"""Space-time kernels at fixed body scale. Only training pairs are grouped."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .core import require
from .profile import Profile, FRAMES

ARMS = ('nine_single','nine_pair','full_single','full_pair')


def influence(bank, path):
    q = path@bank.b
    require(q.shape==(13,3) and np.isfinite(q).all() and np.max(abs(q[:,2]))<1e-5
            and np.linalg.norm(q[0])<1e-5, 'movement')
    q[:,2] = 0
    surface = np.stack([tree.query(q, k=[1,4])[0] for tree in bank.trees])
    require(surface.shape==(49,13,2), 'history length')
    return expit((.20-surface)/.20)


def train(x, y, query, paired):
    require(x.shape[:2]==y.shape and y.shape[1]==2 and (y.sum(1)==1).all(), 'pair')
    flat = x.reshape(-1,x.shape[-1])
    center = flat.mean(axis=0)
    model = LogisticRegression(C=1.,fit_intercept=not paired,max_iter=2000,tol=1e-7)
    design = (x-x[:,::-1]).reshape(flat.shape) if paired else flat-center
    model.fit(design,y.ravel())
    require(model.n_iter_.max()<model.max_iter,'solver convergence')
    s = model.predict_proba(query-center)[:,1]
    require(np.allclose(s,model.predict_proba(query[::-1]-center)[::-1,1],
                        atol=1e-12,rtol=0), 'order')
    return (model,center),s


def work(path, out):
    result = {}
    with np.load(path) as data:
        for name in ARMS:
            t = FRAMES if name.startswith('nine') else np.arange(49)
            x = data['x'][:,:,t].reshape(len(data['y']),2,-1)/np.sqrt(len(t))
            q = data['q'][:,t].reshape(len(data['q']),-1)/np.sqrt(len(t))
            model,result[name] = train(x,data['y'],q,name.endswith('pair'))
            joblib.dump(model,out/(name+'.joblib'))
    with (out/'scores.npz').open('xb') as f:
        np.savez(f,**result)


def launch(out, raw, aux):
    from .natural_fit import locks, camera
    from .natural_score import run
    from .residential import worker
    roster = json.loads((raw/'manager.json').read_bytes())
    order = json.loads((aux/'order.json').read_bytes())
    with np.load(raw/'samples.npz') as x, np.load(aux/'axes.npz') as a:
        d = camera(dict(x),roster,a,order)
    require(np.allclose(d['clock'], np.arange(13)/12, rtol=0, atol=1e-6), 'time index')
    seq = []
    for i, paths in enumerate(d['path']):
        bank = Profile(*(d[k][i] for k in ('z','k','pose','up','times')),frames=np.arange(49))
        seq.append(np.stack([influence(bank,p) for p in paths]))
    seq = np.stack(seq)
    folds = locks(roster)
    y = np.array([row['y'] for row in roster])
    gen = np.random.default_rng(6909)
    scores = {name:np.full(y.size,np.nan) for name in ARMS}
    for j in range(2):
        folder = out/f'fold{j}'
        (folder/'model').mkdir(parents=True)
        tr = gen.permutation(np.flatnonzero(folds!=j))
        ii = gen.permutation(np.flatnonzero(np.repeat(folds==j,2)))
        with (folder/'data.npz').open('xb') as f:
            np.savez(f,x=seq[tr],y=y[tr],q=seq.reshape(-1,49,13,2)[ii])
        worker(folder,'reader.time_pair')
        with np.load(folder/'model/scores.npz') as s:
            for name in ARMS:
                scores[name][ii] = s[name]
    require(all(np.isfinite(s).all() for s in scores.values()), 'incomplete scores')
    with (out/'sealed.npz').open('xb') as f:
        np.savez(f,fold=folds,**{k:v.reshape(y.shape) for k,v in scores.items()})
    run(out,raw,out,ARMS)


if __name__ == '__main__':
    if sys.argv[1] == '/data.npz':
        work(*map(Path,sys.argv[1:]))
    else:
        launch(*map(Path,sys.argv[1:]))
