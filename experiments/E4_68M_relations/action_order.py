"""M27. Dependence on candidate-specific history order. OUT FIT OWNERS MODEL EVENTS."""
from itertools import permutations, combinations
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import relative_events as ev, indirect_score as judge
from .curve_fit import pinned


def order_bound(labels):
    """How many sign constraints could be met by one perfect hindsight scalar per history?"""
    check(len(labels) in (3,4) and labels.dtype==bool, 'event layout')
    wins = labels.astype(int) @ (~labels).astype(int).T
    best = max(sum(wins[i,j] for i,j in combinations(order,2))
               for order in permutations(range(len(labels))))
    return int(wins.sum()),int(best)


def cases(group, labels, length):
    events, cross = {}, []
    for g in np.unique(group):
        rows = np.flatnonzero(group==g)
        use = ~labels['fixed'][rows].any(0)
        danger = labels['danger']
        total,ceiling = order_bound(danger[rows][:,use])
        events[int(g)] = [total,ceiling]
        for i,j in combinations(rows,2):
            a = np.flatnonzero(use & danger[i] & ~danger[j])
            b = np.flatnonzero(use & danger[j] & ~danger[i])
            cross.extend((i,j,x,y) for x in a for y in b)
    q = np.array(cross,dtype=int).reshape(-1,4)
    i,j,a,b = q.T
    matched = np.round(length[i,a],5)==np.round(length[i,b],5)
    return events,q,matched


def joint(score,q):
    i,j,a,b = q.T
    left = score[i,a]-score[j,a]
    right = score[j,b]-score[i,b]
    return dict(n=len(q), both=int(((left>0)&(right>0)).sum()),
                both_actions=int(((score[i,a]>score[i,b]) & (score[j,b]>score[j,a])).sum()),
                interaction=int((left+right>0).sum()), zero=int((left+right==0).sum()))


def report(f,o,m,ref):
    ids,fold,linked,quiet,labels,action,length = judge.align(f,o)
    check((action[:,1]==0).all(), 'STOP must have exactly zero displacement')
    scores,actual = ev.predictions(f,m,ids,quiet)
    group,component = f['group'],o['component']
    h,j,a,clean = ev.pairs(group,component,fold,linked,action,labels)
    h,j,a = h[clean],j[clean],a[clean]
    events,q,equal = cases(group,labels,length)
    check(sum(v[0] for v in events.values())==len(h)==349, 'pair scope')
    raw = {}
    for k,x in scores.items():
        stop = np.broadcast_to(x[:,1:2], x.shape)
        raw.update({k:x,k+'_stop':stop,k+'_difference':x-stop})
    select,edges,orders = ev.rank_original(ids,fold,actual['m23_hy'],raw)
    panels = {}
    for name,mask in dict(all=np.ones(len(ids),bool), remote=~linked,
                          **{'fold'+str(k):fold==k for k in range(4)}).items():
        subset = q[mask[q[:,0]]]
        matched = q[mask[q[:,0]] & equal]
        use = mask[h]
        requests = ev.requests(mask,labels,actual,select,edges,orders)
        basis = [events[int(g)] for g in np.unique(group[mask])]
        rows = {}
        for key,x in raw.items():
            diff = x[h,a]-x[j,a]
            win = int((use & (diff>0)).sum())
            if key in scores:
                replay = ref['panels'][name]['pairs']['no_fixed']['methods'][key]
                check(win==replay['win'] and requests['ranked'][key] ==
                      ref['panels'][name]['original']['ranked'][key], 'M26 dynamic replay')
            rows[key] = dict(win=win, tie=int((use & (diff==0)).sum()),
                             original_win=int((use & (a==0) & (diff>0)).sum()),
                             joint=joint(x,subset), matched=joint(x,matched),
                             budget=requests['ranked'][key])
        panels[name] = dict(n=int(use.sum()), original=int((use & (a==0)).sum()),
                            scalar_bound=sum(b for _,b in basis),
                            cycles=sum(t>b for t,b in basis),
                            joint_events=len(np.unique(group[subset[:,0]])),
                            joint_components=len(np.unique(component[subset[:,0]])),
                            matched_events=len(np.unique(group[matched[:,0]])),
                            actual=requests['actual'],rows=rows)
    return dict(panels=panels, event_bound=events,
                crossed=np.column_stack((ids[q[:,0]],ids[q[:,1]],q[:,2:],equal)).tolist())


def main(out,fit,owners,model,events):
    deps = ev.receipts(out,fit,owners,model)
    key = pinned(out,events)
    ref = json.loads((events/'done.json').read_bytes())
    check(all(ref[k]==v for k,v in deps.items()),'M26 inputs')
    with np.load(fit/'cases.npz') as f, np.load(owners/'cases.npz') as o, \
            np.load(model/'cases.npz') as m:
        results = report(f,o,m,ref)
    seal(out,**deps,events=key,**results,script=digest(Path(__file__)),
         scope='Post hoc development intervention. Cross rows are history i, history j, '
               'action dangerous only in i, action dangerous only in j, equal length flag. '
               'The rank bound uses labels and is not deployable.')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
