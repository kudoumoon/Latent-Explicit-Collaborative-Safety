"""C34. Blind per-request offers, with a sensitivity analysis for call overhead."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from . import gain
from .window import require, checked, write


def bill(record, row):
    paid = record['paid']
    calls = len(paid)
    size = sum(len(r['cols']) for r in paid)
    trace = record['trace']
    require(all(a['q']<b['t'] for a,b in zip(paid,paid[1:]))
            and size==int(row['paid'])==sum(s['count'] for s in trace)<=64
            and trace[-1]['state']==row['status']
            and trace[-1]['q']==float(row['q'])
            and trace[-1]['contact']==bool(int(row['contact'])), 'receipt audit')
    probe = record['probe']
    slow = bool(probe and probe['forced']) or any(
        t['ms']>1000*(t['q']-t['t']) for t in trace)
    return [size,calls,int(slow)]


def records(folder, keys):
    logs = json.loads(checked((folder/'replay.json').read_bytes(),
        '872447355e1df8b4966a51f412a16e53ec18bc1045bf7b475c87352c228516e2'))
    table = list(csv.DictReader(checked((folder/'cases.csv').read_bytes(),
        'b72f3191f7f65f1d575d8457602bbc0501048cf20a729136d75707bb3d552bb9').decode().splitlines()))
    fees, evidence = {}, {}
    require(len(logs)==6, 'future count')
    for arm in ('base','offer4','recent','combo'):
        costs, proof = [], []
        for scene, arms in sorted(logs.items()):
            rows = [r for r in table if r['scene']==scene and r['mode']==arm]
            require(np.array_equal(keys,[[int(r[k]) for k in ('history','side','prefix')]
                                         for r in rows]),'key order')
            costs.append([bill(rec,r) for rec,r in zip(arms[arm],rows,strict=True)])
            proof.append([[r[k] for k in ('truth','status','q','contact')] for r in rows])
        fees[arm] = np.asarray(costs)
        evidence[arm] = proof
    # This cost-only study requires casewise parity in the sealed parent.
    require(all(v==evidence['base'] for v in evidence.values()),'decision loss')
    require(all(not v[:,:,2].any() for v in fees.values()),'late')
    return fees, sorted(logs)


def choose(delta, price):
    return delta[...,0]+price*delta[...,1]>0


def run(out,folder,inputs,parent,pulse):
    keys,early,schedule = gain.bank(folder)
    grams = gain.kernels(inputs,parent,keys)
    fees,scenes = records(pulse,keys)
    available = np.isin(np.arange(len(keys)),early)
    report = {}
    for a,b in [('base','offer4'),('recent','combo')]:
        delta = fees[a]-fees[b]
        y = delta.mean(0)
        forecasts,_,folds = gain.fit_folds(grams,keys,early,y,36,None)
        mean = np.zeros_like(y)
        for f in folds:
            mean[f['held']] = f['train_mean']
        for price in (0,8):
            decisions = {k:choose(v,price) for k,v in forecasts.items()}
            decisions.update(never=np.zeros_like(available), always=available,
                             constant=choose(mean,price), hindsight=choose(y,price))
            for m in ('H','E'):
                decisions['risk_'+m] = np.array([r['risk'][m]>=.5 for r in schedule])
            group = {}
            for name,mask in decisions.items():
                policy = available & mask
                payment = np.where(policy[None,:,None],fees[b],fees[a])
                size,calls,late = payment.sum((0,1)).tolist()
                by_family = []
                for f in folds:
                    ids = f['held']
                    by_family.append((fees[a][:,ids]-payment[:,ids]).sum((0,1)).tolist())
                group[name] = dict(offer=np.flatnonzero(policy).tolist(),
                    paid=size,calls=calls,late=late,cost=size+price*calls,saved=by_family)
            report[b+'_'+str(price)] = dict(policies=group, folds=folds,
                prediction={k:v[early].tolist() for k,v in forecasts.items()},
                actual=y.tolist())
    write(out/'summary.json',dict(keys=keys.tolist(),early=early.tolist(),scenes=scenes,
                                  fees={k:v.tolist() for k,v in fees.items()},results=report))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
