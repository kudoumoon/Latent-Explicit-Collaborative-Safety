"""Cross-fitted forecasts of marginal transitions under a common movement."""
from pathlib import Path
import csv
import io
import json
import sys
import numpy as np

from .window import checked, require, write


def bank(folder):
    schedule = json.loads(checked((folder/'schedule.json').read_bytes(),
        'ac70748ab834074789c1e7c5da28d370c8b98929715aad49dabe79138ad5c075'))
    keys = np.array([r['key'] for r in schedule])
    early = np.flatnonzero([r['q'] < .75 for r in schedule])
    require(len(early)==152 and keys.shape==(189,3), 'cohort')
    return keys, early, schedule


def kernels(inputs, parent, keys):
    import torch
    from .bridge import READERS, seg, PARENT
    with np.load(io.BytesIO(checked((inputs/'inputs.npz').read_bytes(),
            '58b9bcc43ef367bf98813311bc5d6e1485b042df675a253c19aa35c44b4f57c4'))) as f:
        require(np.array_equal(f['rows'], keys), 'raw history registration')
        g = f['geometry'][:,0,:13].astype(float)
    raw = torch.load(io.BytesIO(checked((inputs/'raw.pt').read_bytes(),
        'e03a090ef79cd398744963904b0a447853eb37d52fc08feb63c28d8800776c9c')),
        map_location='cpu', weights_only=True)
    require(raw.shape==(108,2,9,4,2,2048) and raw.dtype==torch.bfloat16, 'B33 domain')
    fields = [m+'_'+f for m in READERS for f in ('risk','tile')]
    roll = seg.replay.load(parent, PARENT, 'requests', fields)
    i,s,j = keys.T
    arrays = {'physical':g}
    for m in READERS:
        arrays[m] = np.column_stack((roll[m+'_risk'][i,s,j], roll[m+'_tile'][i,s,:,j]))
    for m,side in [('B33',s),('wrong33',1-s)]:
        a,b = raw.double().numpy()[i,side].mean(2).transpose(2,0,1,3)
        arrays[m] = np.concatenate(((a+b)/2,b-a),axis=-1).reshape(len(keys),-1)
    return {name: x@x.T for name,x in arrays.items()}


def normalize(k, tr):
    means = k[:,tr].mean(1)
    centered = k - means[:,None] - means[None,:] + means[tr].mean()
    scale = centered.diagonal()[tr].mean()
    require(scale>0 and np.isfinite(scale), 'empty modality')
    return centered/scale


def predict(k, y, tr, te):
    center = y[tr].mean(0)
    coef = np.linalg.solve(k[np.ix_(tr,tr)] + np.eye(len(tr)), y[tr]-center)
    return center+k[np.ix_(te,tr)]@coef


def fit_folds(grams, keys, early, target, size, tie):
    folds = keys[:,0]//size
    pred = {m:np.full_like(target, np.nan, dtype=float) for m in grams}
    cut = np.full(len(keys),np.nan)
    audit = []
    for f in sorted(set(folds)):
        tr = early[folds[early]!=f]
        te = early[folds[early]==f]
        require(len(tr)>0 and len(te)>0, 'empty split')
        cut[te] = (target[tr,0]-target[tr,1]).mean()
        physical = normalize(grams['physical'],tr)
        for m,k in grams.items():
            design = physical if m=='physical' else (physical+normalize(k,tr))/2
            pred[m][te] = predict(design, target, tr, te)
        audit.append(dict(fold=int(f), train=len(tr), held=te.tolist(),
                          train_mean=target[tr].mean(0).tolist()))
    require(all(np.isfinite(v[early]).all() for v in pred.values()),'missing fit')
    return pred, cut, audit


def choices(score, cut, early, splits, tie):
    single, batch = np.ones((2,len(score)),bool)
    single[early] = score[early]>cut[early]
    for fold in splits:
        idx = np.array(fold['held'])
        order = idx[np.lexsort((tie[idx], -score[idx]))]
        batch[order[len(order)//2:]] = False
    return single, batch


def seal(out, grams, keys, early, schedule, target):
    tie = np.random.default_rng(6929).permutation(len(keys))
    assignments = {}
    for group,size in [('family',36),('layout',9)]:
        pred,cut,audit = fit_folds(grams, keys, early, target, size, tie)
        scores = {m:z[:,0]-z[:,1] for m,z in pred.items()}
        for m in ('H','E'):
            scores['inverse_'+m] = -np.array([r['risk'][m] for r in schedule])
        choice = {}
        for m,v in scores.items():
            threshold = cut if m in pred else np.full(len(keys),-.5)
            a,b = choices(v, threshold, early, audit, tie)
            choice[m] = a.tolist()
            choice[m+'_batch'] = b.tolist()
        assignments[group] = dict(folds=audit, decisions=choice,
            predictions={m:v[early].tolist() for m,v in pred.items()})
    write(out/'sealed.json',dict(keys=keys.tolist(),early=early.tolist(),groups=assignments))
    return assignments


def difference(a,b):
    resolved = a['status']!='UNKNOWN'
    other = b['status']!='UNKNOWN'
    require(not (resolved and other and a['status']!=b['status']), 'opposing decisions')
    early = resolved and other and float(b['q'])<float(a['q'])
    late = resolved and other and float(b['q'])>float(a['q'])
    return [int(other and not resolved),int(resolved and not other),int(early),int(late),
            int(b['paid'])-int(a['paid'])]


def run(out, folder, inputs, parent):
    keys, early, schedule = bank(folder)
    grams = kernels(inputs,parent,keys)
    rows = list(csv.DictReader(checked((folder/'cases.csv').read_bytes(),
        'bf16d22bb57a8fa2e30bea4a7e163d2cf6d68776c891db37d50aac0ffe57b5ff').decode().splitlines()))
    pairs = {}
    for scene in sorted({r['scene'] for r in rows}):
        a,b = [[r for r in rows if r['scene']==scene and r['mode']==arm] for arm in ('four','eight')]
        for items in (a,b):
            require(np.array_equal(keys,[[int(r[k]) for k in ('history','side','prefix')]
                                         for r in items]), 'key alignment')
        pairs[scene] = list(zip(a,b,strict=True))
    delta = np.array([[difference(a,b) for a,b in batch] for batch in pairs.values()])
    y = delta.mean(0)
    plans = seal(out,grams,keys,early,schedule,y)
    report = {}
    for name,group in plans.items():
        metrics = {}
        for arm,choice in group['decisions'].items():
            details = {}
            for scene,batch in pairs.items():
                picked = [pair[c] for pair,c in zip(batch,choice,strict=True)]
                changes = np.array([difference(b,row) for (_,b),row in zip(batch,picked,strict=True)])
                counts = {}
                for r in picked:
                    k = r['truth']+'_'+r['status']
                    counts[k] = counts.get(k,0)+1
                details[scene] = dict(counts=counts, compared=changes.sum(0).tolist(),
                                      paid=sum(int(r['paid']) for r in picked))
            metrics[arm] = dict(upgraded=int(np.sum(np.array(choice)[early])), scenes=details)
        err = {m:np.mean((np.asarray(v)-y[early])**2,axis=0).tolist()
               for m,v in group['predictions'].items()}
        report[name] = dict(mse=err, results=metrics)
    write(out/'summary.json', dict(target=y.tolist(), results=report))


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
