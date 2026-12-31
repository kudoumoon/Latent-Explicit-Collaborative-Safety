"""M26. Train error contrasts in matched physical events. OUT PREVIOUS READ OWNERS PANEL PRIOR."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import indirect_fit as base, indirect_score as judge
from .curve_fit import pinned

PINS = dict(previous='7b06ac77950532557635bb453b282b651b4b84c8c839816bb9805994893439e0',
            features='4fbe7f171d326fb90493474e0569af8a1bf6a1a4cac958cd059837673128a275',
            owners=judge.OWNERS, panel='658e5a8f764fe755801b4f7d6d9fb16154054acb090fe7a378714a71ac0056ec',
            prior='7f6f18b41037c4af1b67f417e1936c18576ccdacdcdea95300d5e45c98b92710')
ARMS = ('rgbd','hy','shifted','global_hy','together')
LABELS = ('','active_','any_')


def contrast(indices):
    """A centring projector for each equivalence class."""
    same = (indices[:,None]==indices[None,:]).astype(float)
    return np.eye(len(indices))-same/same.sum(1,keepdims=True)


def event_inverse(n, lengths):
    """Training loss I+P+Q. Its inverse applied once in the dual system."""
    bins = np.round(lengths,5).copy()
    bins[:2] = [-1.,-2.]  # request and STOP cannot borrow an alternative's label
    p = np.kron(np.eye(n),contrast(bins))
    q = np.kron(contrast(np.zeros(n)),np.eye(len(bins)))
    return np.eye(len(p))-.5*(p+q)+(p@q)/3.


def diagonal_blocks(group, action):
    n, m = action.shape[:2]
    blocks = []
    for g in np.unique(group):
        rows = np.flatnonzero(group==g)
        check(len(rows) in (3,4) and (action[rows]==action[rows[0]]).all(), 'unaligned event')
        idx = (rows[:,None]*m + np.arange(m)).reshape(-1)
        lengths = np.linalg.norm(action[rows[0]],axis=-1)
        blocks.append((idx,event_inverse(len(rows),lengths)))
    check(sum(len(x) for x,_ in blocks)==m*n,'incomplete history block')
    return blocks


def train(dist, channels, tr, te, y, blocks):
    """Three alternative supervision tasks share only the factorization."""
    scales = [dist[ch][np.ix_(tr,tr)].mean() for ch in channels]
    check(min(scales)>0., 'degenerate kernel')
    def kernel(i):
        w = np.zeros((len(i),len(tr)))
        for name, s in zip(channels,scales,strict=True):
            w += dist[name][np.ix_(i,tr)]/s
        return np.exp(-w/len(channels))
    gram, query = kernel(tr), kernel(te)
    prior = y.mean(0)
    center = y-prior
    old = gram.copy()
    old.flat[::len(tr)+1] += 1.
    coefs = {}
    for idx,matrix in blocks:
        gram[np.ix_(idx,idx)] += matrix
    outputs = {}
    for k,a in [('',old),('rel_',gram)]:
        coefs[k] = solve(a,center,assume_a='pos',overwrite_a=True)
        outputs[k] = prior + query @ coefs[k]
    return outputs, coefs, prior, np.array(scales)


def run(out, m, x, o, group):
    ids, fold, _, _, _, actions, length = judge.align(m,o)
    check(np.array_equal(ids,x['ids']) and len(np.unique(group))==50 and
          all(len(np.unique(fold[group==g]))==1 for g in np.unique(group)), 'event split')
    n = length.size
    movement = np.concatenate((actions,length[...,None]),axis=-1)
    d = dict(movement=base.square_distances(movement.reshape(n,-1)),
             spatial=base.square_distances(m['geometry_inputs'][...,3:].reshape(n,-1)))
    for k in ('scene','local','shifted','rgbd'):
        a = x[k]
        if k=='scene':
            a = np.repeat(a[:,None,:],34,axis=1)
        d[k] = base.square_distances(a.reshape(n,-1))
    targets = np.stack([o[k].reshape(-1) for k in ('fixed_block','active_block','y')],axis=-1)
    methods = [tag+arm for tag in ('','rel_') for arm in ARMS]
    pred = {t+name:np.full(n,np.nan) for t in LABELS for name in methods}
    files = {}
    for k in judge.FOLDS:
        train_rows = fold!=k
        tr, te = np.flatnonzero(np.repeat(train_rows,34)), np.flatnonzero(np.repeat(~train_rows,34))
        blocks = diagonal_blocks(group[train_rows],actions[train_rows])
        w = dict(train=tr,test=te)
        for arm in ARMS:
            result,coefs,prior,scales = train(d,base.METHODS[arm],tr,te,targets[tr],blocks)
            w[arm+'_scales'],w[arm+'_prior'] = scales,prior
            for tag in ('','rel_'):
                w[tag+arm+'_coef'] = coefs[tag]
                for j,task in enumerate(LABELS):
                    pred[task+tag+arm][te] = result[tag][:,j]
            print(k,arm,len(te),flush=True)
        name = f'weights_{k}.npz'
        files[name] = base.reader.tr.signature_targets.save(out,name,**w)
    check(all(np.isfinite(s).all() for s in pred.values()),'incomplete fold coverage')
    replay = {a:float(np.max(np.abs(pred[a]-m[a].reshape(-1)))) for a in ARMS}
    check(max(replay.values()) < 1.e-9, 'M25 replay')
    files['cases.npz'] = base.reader.tr.signature_targets.save(
        out,'cases.npz',ids=ids,fold=fold,action=actions,length=length,group=group,
        **{k:s.reshape(length.shape) for k,s in pred.items()})
    return files,replay,methods


def main(out,previous,features,owners,panel,prior):
    paths = dict(previous=previous,features=features,owners=owners,panel=panel,prior=prior)
    pins = {k:pinned(out,path) for k,path in paths.items()}
    check(pins==PINS,'M25 receipts')
    for path in (previous,features,owners,panel):
        check(digest(path/'cases.npz') ==
              json.loads((path/'done.json').read_bytes())['files']['cases.npz'],'case digest')
    with np.load(previous/'cases.npz') as m, np.load(features/'cases.npz') as x, \
            np.load(owners/'cases.npz') as o, np.load(panel/'cases.npz') as p:
        files,replay,methods = run(out,m,x,o,p['group'][o['ids']])
    seal(out,**pins,data=base.reader.tr.wide.DATA,files=files,methods=methods,script=digest(Path(__file__)),
         replay=replay,target_order=LABELS,scope='Three independent train-side targets. No inference with peers.')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
