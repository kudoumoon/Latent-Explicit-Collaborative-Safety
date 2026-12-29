"""C5 matched sibling interventions. Offline evidence dependence only."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch

from experiments.E4_67C11_value.intake import digest, dump
from wms.safemove import require
from . import serve

s, c, d = serve.s, serve.c, serve.d
ARMS = ('base','geometry','H','both','first_slot','second_slot','evidence','target','control')


def matched(difference, proof, score):
    size = np.linalg.norm(difference.reshape(len(proof),-1), axis=1)
    target = int(np.where(proof,score,-np.inf).argmax())
    allow = ~proof & (size > 0)
    require(proof.any() and allow.any() and size[target] > 0, 'unmatched substitution')
    control = int(np.where(allow,abs(size-size[target]),np.inf).argmin())
    step = min(size[control],size[target])
    return target,control,step/size[target],step/size[control]


def changes(data, i, donor, side, proof, selected):
    x = {k:v[i].copy() for k,v in data.items()}
    y = {k:v[donor] for k,v in data.items()}
    require(all(np.array_equal(x[k],y[k]) for k in ('moves','index','mask')), 'alignment')
    geo = dict(x,geo=y['geo'],segment=y['segment'])
    variants = dict(base=x,geometry=geo,H=dict(x,h=y['h']),both=y)
    for slot, name in enumerate(('first_slot','second_slot')):
        v = x['h'].copy()
        v[:,slot] = y['h'][:,slot]
        variants[name] = dict(x,h=v)
    idx = x['index'][side*3]
    for key,t,scale in [('evidence',proof,1.),('target',selected[0],selected[2]),
                        ('control',selected[1],selected[3])]:
        v = x['h'].copy()
        v[idx[t]] += scale*(y['h'][idx[t]]-v[idx[t]])
        variants[key] = dict(x,h=v)
    return variants


def summary(z, j, add):
    a = np.arange(len(z))
    v = z[a,:,j]
    sign = 1 if add else -1
    effect = sign*(v-v[:,:1])
    pd = sign*(expit(v)-expit(v[:,:1]))
    shorter = abs(z[:,:,0]-z[:,:1,0])
    require(np.max(abs(z[:,6:,3:]-z[:,:1,3:])) < 1.e-9,'side contamination')
    i,b = ARMS.index('target'),ARMS.index('control')
    result = {}
    for k, name in enumerate(ARMS):
        switched = ((v[:,k] >= 0).astype(int)-(v[:,0] >= 0).astype(int))*sign
        result[name] = dict(correct_delta=int((effect[:,k] > 0).sum()),
                mean_logit=float(effect[:,k].mean()), median_logit=float(np.median(effect[:,k])),
                mean_probability=float(pd[:,k].mean()), changed_correct=int((switched>0).sum()),
                changed_wrong=int((switched<0).sum()), shorter=float(shorter[:,k].mean()))
    return dict(n=len(z), arms=result, beats_control=int((effect[:,i]>effect[:,b]).sum()),
                selective=int(((effect[:,i]>abs(effect[:,b])) & (effect[:,i]>shorter[:,i])).sum()),
                interaction=float((effect[:,3]-effect[:,1]-effect[:,2]).mean()))


@torch.no_grad()
def main(out, seg, pin, cache, earlier, ev, seal):
    torch.set_num_threads(1)
    panel = serve.Service(seg,pin,cache,earlier)
    data = panel.reader.data
    valid = panel.reader.count.swapaxes(-1,-2)>0
    bank = panel.reader.ids
    anchor = np.arange(168)//7*7
    require(np.array_equal(bank,bank[anchor]),'different tile')
    info = c.old.check(ev,seal)
    require(info['trained']==pin and digest(ev/'scores.npz')==info['scores'],'source model')
    with np.load(ev/'scores.npz',allow_pickle=False) as z:
        risk,site = z['prefix_none__risk'],z['prefix_none__chance']
    train = c.old.check(seg,pin)
    require(digest(seg/'predictions.npz')==train['predictions'],'source')
    with np.load(seg/'predictions.npz',allow_pickle=False) as z:
        local = z['prefix_none_0_source'][:,:,0].reshape(valid.shape).argmax(-1)
    onset = valid & ~np.pad(valid[:,:,:-1], ((0,0),(0,0),(1,0),(0,0)))
    hit = serve.pick(onset,local)
    use = panel.reader.base == 'PASS'
    label = valid.any(-1)
    records, rows = [], []
    for h,side,j in np.argwhere(label!=label[anchor]):
        pos,neg = (h,anchor[h]) if label[h,side,j] else (anchor[h],h)
        idx = pos,side,j
        ix = data['index'][pos,side*3]
        selection = matched(data['h'][pos,ix]-data['h'][neg,ix],valid[idx],site[idx])
        records.append([pos,neg,side,j,int(site[idx].argmax()==selection[0]),*selection])
        for i,donor in ((pos,neg),(neg,pos)):
            variants = changes(data,i,donor,side,valid[idx],selection)
            rows.extend(variants[name] for name in ARMS)
    require(len(records)==96, 'paired count')
    inputs = {k:np.stack([row[k] for row in rows]) for k in data}
    rec = np.asarray(records)
    pos,neg,side,j,first = rec[:,:5].astype(int).T
    fold = c.old.FOLD[pos]
    require(np.array_equal(fold,c.old.FOLD[neg]), 'paired folds')
    logits = np.full((len(rows),2,3),np.nan)
    for k in range(6):
        indices = np.flatnonzero(np.repeat(fold==k,2*len(ARMS)))
        for part in range(0,len(indices),16):
            subset = indices[part:part+16]
            x = s.fit.train.batch(inputs,subset,'cpu')
            h = s.embed(panel.reader.models[k],x)
            scores = panel.heads[k](h,torch.zeros(h.shape[:-1],dtype=torch.bool))[0]
            logits[subset] = scores[...,0].reshape(-1,2,3)
    z = logits.reshape(96,2,len(ARMS),2,3)
    for k,idx in enumerate((pos,neg)):
        np.testing.assert_allclose(expit(z[:,k,0]),risk[idx],atol=1.e-10,rtol=1.e-9)
        np.testing.assert_allclose(z[:,k,0],z[:,1-k,3],atol=1.e-10,rtol=1.e-9)
    oriented = np.stack([z[i][:,:,[a,1-a],:].reshape(2,len(ARMS),6)
                         for i,a in enumerate(side)])
    details = d.seal(out/'paired.npz',dict(records=rec,fold=fold,logits=z,local=local,hit=hit))
    groups = dict(all=j>=0, nominated=first==1, at06=j==1, at08=j==2)
    groups.update({f'fold{k}':fold==k for k in range(6)})
    result = {name:{arm:summary(oriented[mask,k],j[mask],k) for k,arm in enumerate(('remove','add'))}
              for name,mask in groups.items() if mask.any()}
    result['local'] = dict(n=onset.any(-1).sum((0,1)).tolist(), hit=hit.sum((0,1)).tolist(),
           review=(use & onset.any(-1)).sum((0,1)).tolist(), review_hit=(use & hit).sum((0,1)).tolist())
    dump(out/'done.json',dict(script=digest(__file__),paired=details,inputs=[pin,s.CACHE,s.PIN,seal],
                             summary=dump(out/'summary.json',result)))


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],*map(Path,sys.argv[4:7]),sys.argv[7])
