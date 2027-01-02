"""C37. Learn the value of retaining an address set for the next observation."""
from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np

from . import bridge, gain, retain
from .window import checked, require, write

SETS = np.asarray(list(combinations(range(8),4)))
MODES = ('front','span','arc','constant','physical','E','H','opposite_H','RGB')


def geometry(first, second, j):
    x,y = (np.asarray(r['z']) for r in (first,second))
    require(x.shape==y.shape==(8,) and first['cols']==second['cols'] and
            first['q']<second['t']<second['q'] and np.isfinite([x,y]).all(),'sequence')
    return np.r_[j, first['q'], x, y, y-x, x<2., y<2.]


def context(first,second,entry):
    features = {'physical':geometry(first,second,entry['key'][2])}
    for m in MODES[5:]:
        features[m] = np.r_[entry['risk'][m],entry['support'][m]]
    return features


def select_geometry(second):
    # Preserve the ranking order within the purchased packet, including for fitted circles.
    z = np.asarray(second['z'])
    near = z[SETS]<2.
    rank = np.argsort(np.argsort(bridge.d.THETA[np.asarray(second['cols'])],kind='stable'))
    gap = np.diff(np.sort(rank[SETS],axis=1),axis=1)
    span = gap.prod(1)
    # D-optimal support for fitting a circle from the recent frame.
    theta = bridge.d.THETA[np.asarray(second['cols'])]
    xy = z[:,None]*np.c_[np.sin(theta),np.cos(theta)]
    mat = np.c_[xy,np.ones(8)][SETS]*near[...,None]
    area = np.linalg.det(mat.transpose(0,2,1)@mat)
    quality = np.lexsort((np.arange(len(SETS)),-span,-area,-near.sum(1)))
    return {'front':0,'span':int(span.argmax()),'arc':int(quality[0])}


def learn(x,y,train,mode):
    names = ['physical'] if mode=='physical' else ['physical',mode]
    mean,scale = [],[]
    for name in names:
        a = x[name][train]
        center = a.mean(0)
        size = np.sqrt(((a-center)**2).sum(1).mean()*len(names))
        require(size>0 and np.isfinite(size),'feature scale')
        mean.extend(center.tolist())
        scale.extend([float(size)]*len(center))
    matrix = (np.hstack([x[n][train] for n in names])-mean)/scale
    label = y[train]
    bias = label.mean(0)
    w = np.linalg.solve(matrix.T@matrix+np.eye(matrix.shape[1]),matrix.T@(label-bias))
    return dict(names=names,center=mean,scale=scale,w=w.tolist(),bias=bias.tolist())


def predict(x,model):
    v = np.concatenate([x[k] for k in model['names']])
    return ((v-model['center'])/model['scale'])@model['w']+model['bias']


def decide(mode,entry,first,second,models):
    if mode=='constant':
        return models['constant']
    if mode in MODES[:3]:
        return select_geometry(second)[mode]
    return int(predict(context(first,second,entry),models[mode]).argmax())


def bind(source,parent):
    keys,_,rows = gain.bank(source)
    support = bridge.seg.replay.load(parent,bridge.PARENT,'requests',
        [m+'_tile' for m in MODES[5:]])
    for row in rows:
        i,s,j = row['key']
        row['support'] = {m:support[m+'_tile'][i,s,:,j].tolist() for m in MODES[5:]}
    return keys,rows


def proof(state,paid,take):
    second,last = retain.compact(paid[1:], [take,take])
    p = retain.certify(state,[second],last,paid[-1]['q'])
    return p['state'],bool(p['contact'])


def run(out,folder,fresh,source,parent,pulse):
    keys,rows = bind(source,parent)
    _,plan,_,states = bridge.prepare(folder,fresh)
    require(np.array_equal(keys,plan['rows']),'C24 keys')
    logs = json.loads(checked((pulse/'replay.json').read_bytes(),
        '872447355e1df8b4966a51f412a16e53ec18bc1045bf7b475c87352c228516e2'))
    ledger,features = [],[]
    for scene,arms in sorted(logs.items()):
        for r,record in enumerate(arms['recent']):
            paid = record['paid']
            if len(paid)!=3:
                continue
            first,second,last = paid
            step = record['trace'][-1]
            require(all(t['cols']==states[r][4][:8].tolist() for t in paid)
                    and last['q']==.75 and record['trace'][1]['more'],'authorization')
            x = context(first,second,rows[r])
            features.append(x)
            baseline = proof(states[r],paid,list(range(8)))
            require(baseline==(step['state'],step['contact']),'parent proof')
            results = [proof(states[r],paid,ids.tolist()) for ids in SETS]
            good = [int(s!='UNKNOWN') for s,c in results]
            ledger.append(dict(row=r,key=keys[r].tolist(),scene=scene,baseline=baseline,
                first=first,second=second,valid=good,proofs=results))
    require(len(ledger)==177 and len(set(r['row'] for r in ledger))==59,'third cohort')
    labels = np.array([r['valid'] for r in ledger])
    groups = np.array([r['key'][0]//36 for r in ledger])
    x = {m:np.stack([a[m] for a in features]) for m in features[0]}
    models = []
    for g in range(3):
        tr = groups!=g
        model = {k:learn(x,labels,tr,k) for k in MODES[4:]}
        model['constant'] = int(labels[tr].sum(0).argmax())
        models.append(model)
    for j,r in enumerate(ledger):
        r['choices'] = {m:decide(m,rows[r['row']],r['first'],r['second'],models[groups[j]])
                        for m in MODES}
    write(out/'models.json',models)
    write(out/'ledger.json',ledger)
    from . import delayed_scene as sim
    for r in ledger:
        i,s,j = r['key']
        label = bridge.d.labels(np.array(sim.gap(i,r['scene'],s,j))).item()
        require(all((state!='REJECT' or label=='PENETRATION') and
                    (state!='PASS' or label!='PENETRATION') and
                    (not tag or label=='CONTACT') for state,tag in r['proofs']),'false proof')
    totals = {}
    for name in MODES:
        hits = np.array([r['valid'][r['choices'][name]] for r in ledger])
        totals[name] = [int(hits[groups==g].sum()) for g in range(3)]
    joint = []
    for key in sorted(set(r['row'] for r in ledger)):
        arms = {r['scene']:r for r in ledger if r['row']==key}
        require(set(arms)=={'fixed','approach','reverse'},'motion family')
        a,b = arms['approach'],arms['reverse']
        require(all(a[k]==b[k] for k in ('first','second','choices')),'prefix collision')
        common = np.array(a['valid'])*arms['fixed']['valid']
        joint.append(int(common.sum()))
    write(out/'summary.json',dict(hits=totals, any=int(labels.any(1).sum()),
          all=int(labels.all(1).sum()), counts=labels.sum(1).tolist(),common=joint,
          baseline=[int(sum(r['baseline'][0]!='UNKNOWN' and groups[i]==g for i,r in enumerate(ledger)))
                    for g in range(3)]))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
