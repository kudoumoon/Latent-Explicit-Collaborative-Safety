"""C28. Estimate risk under specified future mixtures, without modifying execution."""
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .window import checked, write, require

ORIGINAL = ('inward', 'fixed', 'outward')
NEW = ('approach', 'depart', 'reverse')


def fit(x, y, query, monotone=False):
    mu = x.mean(0)
    scale = x.std(0)
    scale[np.ptp(x, axis=0)==0] = 1.
    require(np.isfinite(scale).all() and (scale>0).all() and 0 < y.mean() < 1, 'fold')
    def matrix(z):
        return np.column_stack([np.ones(len(z)), (z-mu)/scale])
    a = matrix(x)
    def loss(w):
        z = a @ w
        value = np.sum(np.logaddexp(0.,z)-y*z) + .5*(w[1:] @ w[1:])
        grad = a.T @ (expit(z)-y)
        grad[1:] += w[1:]
        return value, grad
    bounds = [(None,None)]+[(0 if monotone else None,None)]*x.shape[1]
    res = minimize(loss, np.zeros(a.shape[1]), jac=True, method='L-BFGS-B',
                   bounds=bounds, options={'ftol':1e-13, 'gtol':1e-9, 'maxls':100})
    grad = loss(res.x)[1]
    if monotone:
        grad[1:] = np.where(res.x[1:] == 0, np.minimum(grad[1:], 0.), grad[1:])
    norm = float(np.max(np.abs(grad)))
    require(res.success and np.isfinite(res.x).all() and norm < 1.e-5,
            f'{res.message} after {res.nit} steps, projected gradient {norm}')
    return expit(matrix(query) @ res.x), dict(mu=mu.tolist(), scale=scale.tolist(),
            weights=res.x.tolist(), projected_gradient=norm, iterations=int(res.nit), loss=float(res.fun))


def design(schedule, path):
    keys = np.array([r['key'] for r in schedule])
    blob = checked(path.read_bytes(), '58b9bcc43ef367bf98813311bc5d6e1485b042df675a253c19aa35c44b4f57c4')
    with np.load(io.BytesIO(blob)) as data:
        require(np.array_equal(keys, data['rows']) and len(keys)==189, 'registration')
        idx = [data['features'].tolist().index(k) for k in ('length','arrival','old_margin')]
        g = data['geometry'][:,:,idx]
        require(np.array_equal(g,np.broadcast_to(g[:,:1],g.shape)), 'departure features')
    return keys, g[:,0,:], {k:np.array([r['risk'][k] for r in schedule]) for k in schedule[0]['risk']}


def train(keys, g, scores, label):
    folds = keys[:,0]//36
    output = {'raw_'+k:v for k,v in scores.items()}
    variants = {'physical':g}
    for k,v in scores.items():
        variants['mono_'+k] = v[:,None]
        variants['joint_'+k] = np.column_stack([g,v])
    params = {}
    result = {k:np.full(len(g),np.nan) for k in [*variants,'constant']}
    for j in range(3):
        train_mask = folds!=j
        test = ~train_mask
        target = label[train_mask].mean(1)
        info = dict(n=len(target), mean=float(target.mean()), models={})
        result['constant'][test] = target.mean()
        for k,a in variants.items():
            result[k][test], info['models'][k] = fit(a[train_mask], target,
                                                      a[test], k.startswith('mono_'))
        params[j] = info
    require(all(np.all((v>=0)&(v<=1)) for v in result.values()), 'unassigned')
    return dict(**output, **result), params


def measure(p, y, baseline):
    actual = y=='PENETRATION'
    error = (p>=.5)!=actual
    prior = (baseline>=.5)!=actual
    return dict(brier=float(np.mean((p-actual)**2)), miss=int((error&actual).sum()),
                free_fp=int((error & (y=='FREE')).sum()), contact_fp=int((error & (y=='CONTACT')).sum()),
                fixed=int((~error & prior).sum()), broken=int((error & ~prior).sum()))


def evaluate(output, keys, targets):
    from .ambiguity import analyze
    truth = np.stack([y=='PENETRATION' for y in targets.values()], axis=1)
    f = truth.mean(1)
    counts = truth.sum(1)
    lower = float(np.mean(f*(1.-f)))
    stats = {}
    for k,p in output.items():
        rows = {}
        for scene,y in targets.items():
            metrics = measure(p, y, output['physical'])
            metrics['pairs'] = analyze(y, {'x':np.full(len(y),'UNKNOWN')},
                                       {'p':p},keys)['p']['x']['comparisons']
            rows[scene] = metrics
        brier = float(np.mean((p[:,None]-truth)**2))
        require(abs(brier-lower-np.mean((p-f)**2))<1e-12, 'mixture loss')
        stats[k] = dict(brier=brier, residual=brier-lower, scenes=rows,
                        folds=[float(np.mean(((p[:,None]-truth)**2)[keys[:,0]//36==j]))
                               for j in range(3)])
    return dict(floor=lower, min_errors=int(np.minimum(counts,len(targets)-counts).sum()), models=stats)


def run(out, source, path):
    schedule = json.loads(checked((source/'schedule.json').read_bytes(),
        'ac70748ab834074789c1e7c5da28d370c8b98929715aad49dabe79138ad5c075'))
    keys,g,scores = design(schedule, path)
    cases = list(csv.DictReader(checked((source/'cases.csv').read_bytes(),
        'bf16d22bb57a8fa2e30bea4a7e163d2cf6d68776c891db37d50aac0ffe57b5ff').decode().splitlines()))
    targets = {}
    for s in ORIGINAL+NEW:
        rows = [r for r in cases if r['mode']=='eight' and r['scene']==s]
        require(np.array_equal(keys, [[int(r[c]) for c in ('history','side','prefix')]
                                       for r in rows]), 'group order')
        targets[s] = np.array([r['truth'] for r in rows])
    arms = {'uniform':(ORIGINAL+NEW,ORIGINAL+NEW), 'transfer':(ORIGINAL,NEW)}
    summary = {}
    for mode,(tr,te) in arms.items():
        predictions, params = train(keys,g,scores,np.stack([targets[s]=='PENETRATION' for s in tr],axis=1))
        write(out/(mode+'.json'), params)
        with (out/(mode+'.npz')).open('xb') as f:
            np.savez(f,keys=keys,**predictions)
        summary[mode] = evaluate(predictions, keys, {s:targets[s] for s in te})
    write(out/'summary.json', summary)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
