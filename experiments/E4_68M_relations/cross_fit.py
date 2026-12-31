"""M28. Train on source-eligible physical contrasts. OUT FIT OWNERS FEATURES PREVIOUS."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import solve

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import relative_fit as rel, indirect_fit as base
from .curve_fit import pinned


MODES = ('movement','history','cross')
TARGETS = ('active','any')
FIT = 'dfdcac39b66fa523b78141ed39c548049fdb4949c5399c61c37cd370670e1418'


def directions(y, fixed):
    """Supervised contrasts. One unit direction per informative row or column."""
    check(y.dtype == fixed.dtype == bool and y.shape == fixed.shape and y.ndim == 2,
          'contrast layout')
    keep = ~fixed.any(0) & y.any(0) & ~y.all(0)
    idx = np.arange(y.size).reshape(y.shape)
    movement, history = [], []
    def add(out, indices):
        labels = y.ravel()[indices].astype(float)
        if not len(labels) or labels.max()==labels.min():
            return
        vec = labels-labels.mean()
        v = np.zeros(y.size)
        v[indices] = vec / np.linalg.norm(vec)
        out.append(v)
    for i in range(len(y)):
        add(movement,idx[i,keep])
    for j in np.flatnonzero(keep):
        add(history,idx[:,j])
    return tuple(np.asarray(v).reshape(-1,y.size) for v in (movement,history))


def make_blocks(group, active, fixed, y):
    blocks,stats = [],[]
    for g in np.unique(group):
        ix = np.flatnonzero(group==g)
        a,b = directions(active[ix],fixed[ix])
        # No fixed penetration in any of the histories touched by the comparison.
        all_rows = np.concatenate((a,b))
        check(np.array_equal(active[ix].ravel()[np.any(all_rows!=0,axis=0)],
                             y[ix].ravel()[np.any(all_rows!=0,axis=0)]),'contrast labels')
        cols = (ix[:,None]*active.shape[1]+np.arange(active.shape[1])).ravel()
        identity = np.eye(len(cols))
        matrices = {k:solve(identity+u.T@u,identity,assume_a='pos')
                    for k,u in zip(MODES,(a,b,all_rows),strict=True)}
        blocks.append((cols,matrices))
        stats.append([int(g),len(a),len(b)])
    return blocks,stats


def regression(dist, channels, tr, te, labels, blocks):
    scales = np.array([dist[k][np.ix_(tr,tr)].mean() for k in channels])
    check(min(scales)>0.,'feature scale')
    def kernel(i):
        x = np.zeros((len(i),len(tr)))
        for name,scale in zip(channels,scales,strict=True):
            x += dist[name][np.ix_(i,tr)]/scale
        return np.exp(-x/len(channels))
    gram, query = kernel(tr), kernel(te)
    prior = labels.mean(0)
    for mode in MODES:
        matrix = gram.copy()
        for ids, inverses in blocks:
            matrix[np.ix_(ids,ids)] += inverses[mode]
        coef = solve(matrix,labels-prior,assume_a='pos',overwrite_a=True)
        yield mode, prior + query@coef, coef, prior, scales


def train(out, f, o, x, prev):
    ids, fold, _, _, _, action, length = rel.judge.align(f,o)
    group = f['group']
    check(all(np.array_equal(ids,p['ids']) for p in (prev,x))
          and np.array_equal(action,prev['action']) and np.array_equal(fold,prev['fold']),
          'feature panel')
    check(all(len(np.unique(fold[group==g]))==1 and (np.ptp(action[group==g],axis=0)==0).all()
              for g in np.unique(group)), 'aligned histories')
    n = length.size
    d = dict(movement=base.square_distances(np.concatenate(
                [action,length[...,None]],axis=-1).reshape(n,-1)),
             spatial=base.square_distances(prev['geometry_inputs'][...,3:].reshape(n,-1)))
    for key in ('rgbd','local','shifted','scene'):
        a = x[key]
        if key=='scene':
            a = np.repeat(a[:,None,:],34,axis=1)
        d[key] = base.square_distances(a.reshape(n,-1))
    fixed, active, y = (o[k] for k in ('fixed_block','active_block','y'))
    labels = np.column_stack([active.ravel(),y.ravel()])
    predictions = {f'{target}_{mode}_{arm}':np.full(n,np.nan)
                   for target in TARGETS for mode in MODES for arm in rel.ARMS}
    files,stats = {},{}
    for k in range(4):
        train_rows = fold!=k
        tr, te = (np.flatnonzero(np.repeat(m,34)) for m in (train_rows,~train_rows))
        blocks,stats[k] = make_blocks(group[train_rows],active[train_rows],fixed[train_rows],y[train_rows])
        weights = dict(train=tr,test=te)
        for arm in rel.ARMS:
            for mode,val,coef,prior,scale in regression(d,base.METHODS[arm],tr,te,labels[tr],blocks):
                weights[arm+'_prior'],weights[arm+'_scales'] = prior,scale
                weights[mode+'_'+arm] = coef
                for i,target in enumerate(TARGETS):
                    predictions[f'{target}_{mode}_{arm}'][te] = val[:,i]
            print('trained',k,arm,flush=True)
        name = f'weights_{k}.npz'
        files[name] = base.reader.tr.signature_targets.save(out,name,**weights)
    check(all(np.isfinite(p).all() for p in predictions.values()), 'score coverage')
    files['cases.npz'] = base.reader.tr.signature_targets.save(out,'cases.npz',ids=ids,fold=fold,
        **{k:p.reshape(length.shape) for k,p in predictions.items()})
    return files, list(predictions), stats


def main(out, fit, owners, features, previous):
    paths = dict(fit=fit,owners=owners,features=features,previous=previous)
    pins = {k:pinned(out,path) for k,path in paths.items()}
    for key,path in paths.items():
        expected = FIT if key=='fit' else rel.PINS[key]
        check(pins[key]==expected and digest(path/'cases.npz')==
              json.loads((path/'done.json').read_bytes())['files']['cases.npz'], 'snapshot '+key)
    with np.load(fit/'cases.npz') as f, np.load(owners/'cases.npz') as o, \
            np.load(features/'cases.npz') as x, np.load(previous/'cases.npz') as prev:
        files,methods,stats = train(out,f,o,x,prev)
    seal(out,**pins,files=files,methods=methods,stats=stats,target_order=TARGETS,
         data=base.reader.tr.wide.DATA,script=digest(Path(__file__)),
         scope='Only training labels form contrasts. No history bank or other candidates at inference. '
               'Stats per training fold list event, row directions, column directions.')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
