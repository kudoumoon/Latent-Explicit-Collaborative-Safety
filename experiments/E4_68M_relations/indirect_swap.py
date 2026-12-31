"""M25b. Frozen-kernel interventions. OUT FIT READ OWNERS SCORE DENSE_SCORE."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import indirect_fit as fit, indirect_score as judge
from .curve_fit import pinned


SWAPS = dict(hy=('hy','local'), shifted=('shifted','shifted'), together=('together','local'),
             rgbd=('rgbd','rgbd'), spatial=('geometry','spatial'), spatial_hy=('hy','spatial'))


def intervention(dist, blocks, target, source, recipient, tr, weights, arm):
    """Exchange one descriptor, never the training basis, coefficients or Movement."""
    check(target in blocks and len(source)==len(recipient), 'intervention')
    scales, prior, alpha = (weights[arm+'_'+k] for k in ('scales','prior','coef'))
    def run(start):
        take = slice(start, start+256)
        summed = np.zeros((len(recipient[take]), len(tr)))
        for k, scale in zip(blocks, scales, strict=True):
            rows = source[take] if k==target else recipient[take]
            summed += dist[k][np.ix_(rows,tr)]/scale
        return prior + np.exp(-summed/len(blocks)) @ alpha
    return np.concatenate([run(i) for i in range(0,len(source),256)]) if len(source) else np.empty(0)


def tally(base, edited, use, histories, components):
    before, after = base[use], edited[use]
    good, changed = before>0, after>0
    out = dict(n=len(before), correct=int(good.sum()), swap_correct=int(changed.sum()),
               lost=int((good & ~changed).sum()), gained=int((~good & changed).sum()),
               ties=int((before==0).sum()), swap_ties=int((after==0).sum()),
               margin_loss=float((before-after).mean()) if len(before) else None)
    for name, group in [('history', histories), ('component',components)]:
        g = group[use]
        delta = np.array([int(good[g==c].sum())-int(changed[g==c].sum()) for c in np.unique(g)])
        out[name] = [int((delta>0).sum()), int((delta==0).sum()), int((delta<0).sum())]
    return out


def provenance(owners, dense):
    masks = {k:np.zeros_like(owners['quiet']) for k in ('uncovered','no_dense')}
    ids = {int(h):j for j,h in enumerate(owners['ids'])}
    for h,a,_,_,_,bad,_,point,sparse,full in dense['cases']:
        if bad:
            j = ids[h]
            check(owners['y'][j,a] and owners['quiet'][j,a], 'joint miss')
            masks['uncovered'][j,a] = not point and sparse<0
            masks['no_dense'][j,a] = full<0
    check(masks['uncovered'].sum()==464, 'M23 joint support')
    masks.update(outside=owners['visibility']=='outside_all_frusta', fixed=owners['fixed_block'],
                 active=owners['active_block'], all=owners['y'])
    return masks


def paired(f, read, owners, directory, masks):
    ids, fold, linked, quiet, labels, actions, length = judge.align(f,owners)
    h,a,b = judge.alternatives(quiet, labels, actions, length)
    n = quiet.size
    dist = dict(movement=fit.square_distances(np.concatenate([actions,length[...,None]],-1).reshape(n,-1)),
                spatial=fit.square_distances(f['geometry_inputs'][...,3:].reshape(n,-1)))
    for name in ('rgbd','local','shifted'):
        dist[name] = fit.square_distances(read[name].reshape(n,-1))
    use = {k:v[h,a] for k,v in masks.items()}
    use['remote'] = ~linked[h]
    result = {}
    arrays = dict(pair=np.stack([ids[h],a,b],axis=1))
    for tag,(arm,key) in SWAPS.items():
        pred = f[arm]
        base = pred[h,a]-pred[h,b]
        changed = np.full((len(h),2),np.nan)
        error = 0.
        for k in judge.FOLDS:
            ix = fold[h]==k
            tr = np.flatnonzero(np.repeat(fold!=k,34))
            te = np.flatnonzero(np.repeat(fold==k,34))
            with np.load(directory/f'weights_{k}.npz') as w:
                check(np.array_equal(w['train'],tr) and np.array_equal(w['test'],te), 'fold replay')
                def predict(src,dst):
                    return intervention(dist, fit.METHODS[arm], key, src, dst, tr, w, arm)
                error = max(error,float(np.abs(predict(te,te)-pred.flat[te]).max()))
                check(error < 1.e-9, 'replay error')
                i, j = h[ix]*34+a[ix], h[ix]*34+b[ix]
                changed[ix,0],changed[ix,1] = predict(j,i),predict(i,j)
        check(np.isfinite(changed).all(), 'all intervened')
        after = changed[:,0]-changed[:,1]
        arrays[tag] = np.stack([pred[h,a],pred[h,b],*changed.T],-1)
        result[tag] = dict(error=error,
                           panels={k:tally(base,after,u,ids[h],owners['component'][h]) for k,u in use.items()})
    return arrays,result


def coverage(owners,score,masks):
    ids = {int(v):j for j,v in enumerate(owners['ids'])}
    gains = {}
    for name, cases in score['top5_cases'].items():
        row = np.zeros_like(owners['quiet'])
        for h,a in cases:
            row[ids[h],a] = True
        check(row.sum()==len(cases) and not (row & ~owners['quiet']).any(), 'top5 eligibility')
        c = owners['component']
        gains[name] = dict(counts={k:int((row & v).sum()) for k,v in masks.items()},
                           by_component={str(k):[int(row[c==k].sum()),int((row & owners['y'])[c==k].sum())]
                                         for k in np.unique(c)})
    return gains


def main(out, directory, features, owners, score, dense):
    pins = {}
    for key,p in dict(fit=directory,features=features,owners=owners,score=score,dense=dense).items():
        pins[key] = pinned(out,p)
        receipt = json.loads((p/'done.json').read_bytes())
        for name,sha in receipt.get('files',{}).items():
            check(digest(p/name)==sha, 'file integrity')
    training, report, observed = [json.loads((d/'done.json').read_bytes()) for d in (directory,score,dense)]
    check(pins['owners']==judge.OWNERS==training['owners']==report['owners']
          and report['fit']==pins['fit'] and training['features']==pins['features']
          and training['methods']==list(fit.METHODS), 'input provenance')
    with np.load(directory/'cases.npz') as f, np.load(features/'cases.npz') as r, \
            np.load(owners/'cases.npz') as o:
        check(np.array_equal(o['ids'],r['ids']), 'feature alignment')
        masks = provenance(o,observed)
        rows,results = paired(f,r,o,directory,masks)
        gains = coverage(o,report,masks)
    files = {'cases.npz':fit.reader.tr.signature_targets.save(out,'cases.npz',**rows)}
    seal(out, **pins, results=results, coverage=gains, files=files, script=digest(Path(__file__)),
         scope='Swap one query descriptor. Histories and components count original better / equal / worse. '
               'Coverage by component counts all top5 alerts / dangerous. Development-only reliance test.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
