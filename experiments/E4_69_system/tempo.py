"""A constant-arc-speed reference for the current request only. Never an executed action."""
import io
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy.special import expit

from .natural_fit import camera,locks
from .natural_score import run as grade
from .residential import Profile,require,verify,archive
from .uniform import MODES,UNIFORM


def baseline(path):
    steps = np.linalg.norm(np.diff(path,axis=0),axis=1)
    require(np.isfinite(steps).all() and path.shape==(13,3),'request')
    if np.max(abs(steps-steps.mean()))<=1.e-6:
        return None
    s = np.r_[0.,np.cumsum(steps)]
    keep = np.r_[True,steps>0]
    return np.stack([np.interp(np.linspace(0,s[-1],13),s[keep],col[keep]) for col in path.T],1)


def vector(bank,path):
    q = path@bank.b
    require(np.max(abs(q[:,2]))<1e-5,'horizontal')
    q[:,2] = 0
    z = np.stack([tree.query(q,k=[1,4])[0] for tree in bank.trees])
    return expit((.2-z)/.2)


def infer(bank,path,models):
    actual = vector(bank,path)
    ref = baseline(path)
    comp = None if ref is None else vector(bank,ref)
    results = {}
    for name,(model,mean) in models.items():
        value = model.decision_function((actual.ravel()/3-mean)[None])[0]
        offset = 0. if comp is None else model.decision_function((comp.ravel()/3-mean)[None])[0]
        results[name] = (expit(value),expit(value-offset))
    return actual,ref is not None,results


def run(out,raw,aux,prior):
    pins = next(j['sha256'] for j in json.loads(Path(
        'docs/goal/E4_69/results/c914_jobs.json').read_bytes()) if j['job']=='e469uniform1')
    rows = json.loads((raw/'manager.json').read_bytes())
    with np.load(raw/'samples.npz') as x, np.load(aux/'axes.npz') as a:
        data = camera(dict(x),rows,a,json.loads((aux/'order.json').read_bytes()))
    folds = locks(rows)
    results = {name:np.full((len(rows),2,2),np.nan) for name in MODES}
    changed = np.zeros((len(rows),2),bool)
    vectors = np.empty((len(rows),2,9,13,2))
    rng = np.random.default_rng(6909)
    for j in range(2):
        models = {}
        for m in MODES:
            path = f'fold{j}/model/{m}.joblib'
            models[m] = joblib.load(io.BytesIO(verify(prior/path,pins[path])))
        for i in np.flatnonzero(folds==j):
            bank = Profile(*(data[k][i] for k in ('z','k','pose','up','times')),frames=UNIFORM)
            for a,path in enumerate(data['path'][i]):
                vectors[i,a],changed[i,a],pairs = infer(bank,path,models)
                for m in MODES:
                    results[m][i,a] = pairs[m]
        rng.permutation(np.flatnonzero(folds!=j))
        ii = rng.permutation(np.flatnonzero(np.repeat(folds==j,2)))
        key = f'fold{j}/data.npz'
        expected = archive(prior/key,pins[key])['q']
        require(np.array_equal(vectors.reshape(-1,9,13,2)[ii],expected),'C14 inputs')
    scores = {}
    for m,r in results.items():
        scores[m] = r[:,:,0]
        scores['pace_'+m] = r[:,:,1]
    with (out/'sealed.npz').open('xb') as file:
        np.savez(file,fold=folds,changed=changed,**scores)
    old = archive(prior/'cases.npz',pins['cases.npz'])
    for m in MODES:
        require(np.allclose(old[m],scores[m],rtol=0,atol=1e-12),'C14 probabilities')
    grade(out,raw,out,list(scores))
    report = {}
    for j,side in enumerate(('primary','reverse')):
        sel = folds==j
        y = old['y'][sel]
        d = {'affected':int(changed[sel].sum()),'danger':int((changed[sel]&y).sum())}
        for m in MODES:
            x,z = results[m][sel].transpose(2,0,1)>=.5
            d[m] = {name:dict(add=int((~x & z & mask).sum()),lose=int((x & ~z & mask).sum()))
                    for name,mask in [('danger',y),('free',~y)]}
        report[side] = d
    with (out/'effects.json').open('x') as f:
        json.dump(report,f,indent=2)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
