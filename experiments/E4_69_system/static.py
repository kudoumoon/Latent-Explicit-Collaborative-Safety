"""E4.69 C2. Same requests for offline alarm, nomination and V3 decision replay."""
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.stats import rankdata

from .core import require

CONFIG = '8f95be14c888ba21896e8a9da4e96d9165aed30a92479548b2e2ae8c28432003'
RECEIPT = '93747d822aa3b682f5421631ab70834118787c5fee1547db8fe0f9eeebe3d38c'


def pinned(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, path.name)
    return raw


def rates(p, y):
    """Tied ranks for AUC, staircase AP, ten equal-width probability bins."""
    require(p.shape == y.shape and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
            and y.dtype == bool and y.any() and not y.all(), 'probability or target')
    p, y = p.ravel(), y.ravel()
    n = int(y.sum())
    auc = (rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(p)-n))
    order = np.argsort(-p, kind='stable')
    end = np.flatnonzero(np.r_[p[order][:-1] != p[order][1:], True])
    tp = np.cumsum(y[order])[end]
    ap = np.sum((tp/(end+1))*np.diff(np.r_[0,tp]))/n
    ece = np.abs(np.bincount(np.minimum((p*10).astype(int), 9), weights=p-y)).sum()/len(y)
    return dict(n=len(y), danger=n, brier=float(np.mean((p-y)**2)), auc=float(auc),
                average_precision=float(ap), ece10=float(ece), miss=int(((p<.5)&y).sum()))


def decision(base, receipt):
    site, count, refute = receipt
    issued = site >= 0
    require(not (issued & (base != 'PASS')).any() and ((count >= 0) == issued).all()
            and (receipt[:, ~issued] == -1).all() and not ((count>0)&(refute!=0)).any(),
            'invalid physical receipt')
    return np.where(count > 0, 'REJECT', base)


def judge(base, final, y, receipt, family):
    permit = final == 'PASS'
    missed = (y == 'PENETRATION') & permit
    issued = receipt[0] >= 0
    changed = base != final
    return dict(requests=y.size, purchased=int(issued.sum()), pixels=int(issued.sum())*1024,
                missed=int(missed.sum()), corrected=int((changed & (y=='PENETRATION')).sum()),
                free_pass=int(((y=='FREE') & permit).sum()),
                contact_pass=int(((y=='CONTACT') & permit).sum()),
                contact_reject=int(((y=='CONTACT') & (final=='REJECT')).sum()),
                unknown=int((final=='UNKNOWN').sum()),
                miss_by_family=[int(missed[family==k].sum()) for k in range(6)],
                cost_by_family=[int(issued[family==k].sum()) for k in range(6)])


def metrics(row, counts, y, allow, pairs):
    p = row['risk']
    danger = y == 'PENETRATION'
    order = np.argsort(-row['site'], axis=-1, kind='stable')
    hits = np.take_along_axis(counts, order, axis=-1) > 0
    hit = hits[...,0]
    first = np.where(hits.any(-1), hits.argmax(-1)+1, np.inf)
    x = dict(all=rates(p,danger), permitted=rates(p[allow],danger[allow]),
             free_alarm=int(((p>=.5)&(y=='FREE')).sum()),
             contact_alarm=int(((p>=.5)&(y=='CONTACT')).sum()),
             hit1=int((hit&danger).sum()), hit4=int(((first<=4)&danger).sum()),
             mrr=float(np.mean(1/first[danger])), hit_permitted=int((allow&danger&hit).sum()),
             alarm_hit=int(((p>=.5)&hit&danger).sum()), quiet_hit=int(((p<.5)&hit&danger).sum()))
    for name, keys in pairs.items():
        delta = np.array([p[a]-p[b] for a,b in keys])
        x[name] = dict(n=len(keys), rank=int((delta>0).sum()), ties=int((delta==0).sum()),
                       both=sum(int(p[a]>=.5>p[b]) for a,b in keys),
                       hit_rank=sum(int(hit[a] and p[a]>p[b]) for a,b in keys))
    return x


def main(out, run):
    from experiments.E4_68C_future import policy
    from experiments.E4_68A_relation import contrast
    d, r = policy.d, policy.r
    require((run/'exit').read_text().strip()=='0', 'parent failed')
    prior = json.loads(pinned(run/'done.json', RECEIPT))
    args = shlex.split(pinned(run/'config', CONFIG).decode())
    require(args[0]=='policy' and Path(args[1])==run, 'command')
    root, cache, seg, labels = map(Path,args[2:6])
    models, pins = d.load(root,args[6:])
    require(pins == prior['models'] and len(models)==36, 'training identity')
    meta = r.m.check(cache, r.serve.s.CACHE)
    require(d.digest(cache/'panel.npz') == meta['panel'], 'panel digest')
    with np.load(cache/'panel.npz', allow_pickle=False) as src:
        require(set(src.files)==set('base ids wide old gap low H Z RGB c16 counts'.split()), 'panel fields')
        panel = {k:src[k] for k in ('ids','base','low','gap','RGB')}
    base, ids = panel['base'],panel['ids']
    family = r.c.old.FOLD
    allow = base == 'PASS'
    require(allow.sum()==640 and (base=='REJECT').sum()==368, 'base')
    plans, static = d.initial(panel,models)
    orders, traces = {}, {}
    for key in ('center',*static,*models):
        orders[key+'__fixed'] = (allow, plans[key])
    for key,row in models.items():
        site = plans[key]
        p = row['risk'] >= .5
        s = policy.triggers(row['pred'],site)
        traces[key+'__risk'] = row['risk']
        traces[key+'__ranking'] = np.argsort(-row['site'],axis=-1,kind='stable')
        for gate,active in [('alarm',p),('source',s),('either',p|s)]:
            orders[key+'__'+gate] = (allow & active,site)
    orders['V3'] = (np.zeros_like(allow),plans['center'])
    for key,(active,site) in orders.items():
        traces[key] = np.where(active,site,-1)
    np.savez_compressed(out/'before.npz', **traces)
    info = r.m.check(seg, r.SEG)
    require(info['cache']==r.serve.s.CACHE, 'bank cache')
    bank = r.m._npz(seg/'physical.npz',info['physical'],('ids','counts','refuted'))
    require(np.array_equal(ids,bank['ids']), 'addresses')
    receipts = {k:r.pay(active,site,bank) for k,(active,site) in orders.items()}
    after = {k:decision(base,rec) for k,rec in receipts.items()}
    np.savez_compressed(out/'after.npz', base=base, ids=ids, family=family, **after,
                        **{k+'__paid':v for k,v in receipts.items()})
    print('sealed',len(after),'policies', flush=True)
    r.physical(out,root,panel,{},bank,{k+'__paid':v for k,v in receipts.items()},receipts['center__fixed'])
    print('verified V3 and paid replies', flush=True)
    target = policy.learn.supplemental(labels,ids)
    require(np.array_equal(base,target['base']), 'V3 key drift')
    y, pairs = contrast.validate(ids,bank['counts'],target['truth'])
    np.savez_compressed(out/'labels.npz',truth=y,counts=bank['counts'])
    report = dict(system={k:judge(base,a,y,receipts[k],family) for k,a in after.items()},
                  implicit={k:metrics(row,bank['counts'],y,allow,pairs) for k,row in models.items()})
    with (out/'static.json').open('x') as f:
        json.dump(report,f,sort_keys=True,allow_nan=False)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
