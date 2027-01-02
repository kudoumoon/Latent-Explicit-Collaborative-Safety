"""C36. Compare ranking within and across motion lengths without mixing OOF folds."""
from pathlib import Path
import csv
import json
import sys

import numpy as np

from . import gain
from .window import checked, require, write

ARCHIVE = Path('docs/goal/E4_69/results/c29_35')
FUTURES = ('inward','fixed','outward','approach','depart','reverse')


def paired(score, y, key):
    h,s,j = key.T
    i,k = np.where(y[:,None]>y)
    gap = score[i]-score[k]
    subsets = dict(equal=j[i]==j[k], cross=j[i]!=j[k],
                   cross_same_history=(j[i]!=j[k])&(h[i]==h[k]),
                   pure_length=(j[i]!=j[k])&(h[i]==h[k])&(s[i]==s[k]))
    rows = {}
    for name,mask in subsets.items():
        d = gap[mask]
        rows[name] = [len(d),int((d>1.e-10).sum()),int((abs(d)<=1.e-10).sum())]
    return rows


def center_length(values, keys, tr):
    levels = keys[:,2]
    means = []
    for j in range(3):
        ids = tr[levels[tr]==j]
        require(len(ids)>0,'no training support for length')
        means.append(values[ids].mean())
    return np.array(means)[levels]


def fit(values, y, tr, te):
    x = np.asarray(values,float)
    if x.ndim==1:
        x = x[:,None]
    x = x-x[tr].mean(0)
    return gain.predict(x@x.T,y,tr,te)


def forecast(keys, early, grams, scores, y):
    groups = keys[:,0]//36
    models = {}
    support = []
    for g in range(3):
        tr,te = [early[mask] for mask in (groups[early]!=g,groups[early]==g)]
        level = center_length(y,keys,tr)
        result = dict(length=level[te],mean=np.full(len(te),y[tr].mean()))
        for name,v in scores.items():
            result['raw_'+name] = v[te]
            result['fit_'+name] = fit(v,y,tr,te)
            # Separate training-fold group means, then fit a single common within-length slope.
            centered = v-center_length(v,keys,tr)
            result['within_'+name] = level[te]+fit(centered,y-level,tr,te)
        geom = gain.normalize(grams['physical'],tr)
        for name,k in grams.items():
            gram = geom if name=='physical' else (geom+gain.normalize(k,tr))/2
            result[name] = gain.predict(gram,y,tr,te)
        for name,v in result.items():
            models.setdefault(name,np.full(len(keys),np.nan))[te] = v
        support.append(dict(held=te.tolist(),train=tr.tolist(),by_length=[
            dict(n=int((keys[tr,2]==j).sum()),target=float(level[np.where(keys[:,2]==j)[0]]))
            for j in range(3)]))
    return models,support


def stats(p, y, keys, early, folds):
    require(np.isfinite(p[early]).all(),'prediction coverage')
    per = []
    for group in folds:
        te = np.asarray(group['held'])
        per.append(paired(p[te],y[te],keys[te]))
    total = {}
    for kind in per[0]:
        cells = [x[kind] for x in per]
        n,w,t = map(int,np.sum(cells,axis=0))
        nonempty = [(a+.5*b)/m for m,a,b in cells if m]
        total[kind] = dict(n=n,win=w,tie=t,micro=(w+.5*t)/n if n else None,
                           macro=float(np.mean(nonempty)) if n else None)
    return dict(total=total,fold=per,mse=float(np.mean((p[early]-y[early])**2)),
                predicted=p[early].tolist())


def load(folder,inputs,parent):
    keys, early, schedule = gain.bank(folder)
    old = json.loads(checked((ARCHIVE/'c34_summary.json').read_bytes(),
        '0e0f40312a4c020cd2ef3eea14fcf26798cb877bbcdb25f49da91db96a959fc6'))
    require(np.array_equal(keys,old['keys']) and np.array_equal(early,old['early']),'registration')
    rows = list(csv.DictReader(checked((folder/'cases.csv').read_bytes(),
        'bf16d22bb57a8fa2e30bea4a7e163d2cf6d68776c891db37d50aac0ffe57b5ff').decode().splitlines()))
    records = []
    for scene in FUTURES:
        base,more = [[r for r in rows if r['scene']==scene and r['mode']==mode]
                     for mode in ('four','eight')]
        require(all(np.array_equal(keys,[[int(r[k]) for k in ('history','side','prefix')]
                                       for r in group]) for group in [base,more]),'same requests')
        fees = old['fees']['combo'][old['scenes'].index(scene)]
        records.append([[int(b['truth']=='PENETRATION'),
                         int(b['status']!='UNKNOWN')-int(a['status']!='UNKNOWN'),
                         int(fee==4)] for a,b,(fee,_,_) in zip(base,more,fees,strict=True)])
    y = np.asarray(records)
    score = {m:np.asarray([r['risk'][m] for r in schedule])
             for m in ('H','E','opposite_H','RGB')}
    return keys,early,gain.kernels(inputs,parent,keys),score,y


def run(out,folder,inputs,parent):
    keys,early,grams,scores,y = load(folder,inputs,parent)
    result = {}
    for split,tr,te in [('all',slice(None),slice(None)),('shift',slice(3),slice(3,6))]:
        for j,task in enumerate(('risk','more','probe')):
            u,v = y[tr,:,j].mean(0),y[te,:,j].mean(0)
            oriented = {m:(1.-x if task=='more' else x) for m,x in scores.items()}
            predictions,folds = forecast(keys,early,grams,oriented,u)
            result[split+'_'+task] = dict(folds=folds, target=v[early].tolist(),
                models={m:stats(p,v,keys,early,folds) for m,p in predictions.items()})
    write(out/'ranking.json',dict(keys=keys.tolist(),early=early.tolist(),
          future=FUTURES,labels=y[:,early].tolist(),results=result))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
