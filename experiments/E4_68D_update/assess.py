"""D1 and D2. Assess the sealed C5 checkpoint predictions on all requests."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_68A_relation import contrast
from experiments.E4_68C_future import dispatch as cd, measure, policy
from . import interaction, paid, train
from .train import a, b, c, digest, dump, require

PIN = 'd618233fd455ab46dbcba79fd0c6b92b0bd1149e2776dbedd8461f998747602f'


def load(root, pairs):
    rows, stamp, old = {}, {}, []
    require(pairs and len(pairs)%2 == 0,'receipt pairs')
    future = {}
    for folder, pin in zip(pairs[::2], pairs[1::2]):
        folder = Path(folder)
        m = cd.r.m.check(folder,pin)
        d_run = m['script'] in (digest(train.__file__),digest(interaction.__file__))
        if not d_run:
            old.extend([str(folder),pin])
            if m['script'] != digest(c.__file__):
                continue
        require(m['cache'] == a.s.CACHE and m['seg'] == a.SEG and m['teacher']==PIN
                and m['capture']==b.prior(root,'a68capture3')[1] and m['seed'] in a.SEEDS
                and m['labels']==cd.r.m.PIN and m['reader']==digest(b.__file__)
                and m['epochs']==a.EPOCHS and digest(folder/'fits.json')==m['fits'], 'fit')
        fits = json.loads((folder/'fits.json').read_bytes())
        for arm in m['arms']:
            name = arm+str(m['seed'])
            if not d_run and arm not in ('clearance','shuffle','delta'):
                continue
            path = folder/(arm+'.npz')
            require(digest(path) == m['files'][path.name], 'prediction hash')
            with np.load(path,allow_pickle=False) as x:
                future[name] = expit(x['future'][:, :2, :, 2])
                if not d_run:
                    continue
                require(name not in rows, 'duplicate')
                for k in range(6):
                    trace = fits[arm+str(k)]
                    require(trace['held']==np.flatnonzero(paid.FAMILY==k).tolist()
                            and len(trace['losses'])==a.EPOCHS and np.isfinite(trace['losses']).all(),
                            'held fold')
                keys = [mode+'_'+head for mode in ('neutral','refute')
                        for head in ('event','source','q')]
                prior = cd.prior({k:x[k] for k in keys})
                if arm != 'mean':
                    feedback = {k:x['paid_'+k] for k in keys}
                    before = cd.prior(feedback)
                    require(all(np.array_equal(before[k],prior[k]) for k in ('site','q','risk')),
                            'response reached independent forecast')
                    prior['paid'] = feedback
                rows[name], stamp[name] = prior,pin
    if old:
        frozen, prior_pins = cd.load(root,old)
        for key, row in frozen.items():
            if key[:-4] in ('split','clearance','shuffle','delta','delta_old','binary','none','pixels'):
                require(key not in rows,'name overlap')
                rows[key],stamp[key] = row,prior_pins[key]
    return rows,stamp,future


def within(prediction, proof, gap):
    """Evaluation only. Partial out the exact strata preserved in the C shuffle."""
    truth = .5-np.arctan(gap[:,1:]/c.RADIUS)/np.pi
    require(prediction.shape==truth.shape and np.isfinite(prediction).all(), 'forecast shape')
    outcome, details = {}, []
    for j in range(2):
        label = (8*(np.arange(len(proof))[:,None]%2)+4*proof[:,-1]+
                 2*(proof[:,j+1]&~proof[:,j])+proof[:,j+1])
        sums = np.zeros(3)
        for key in np.unique(label):
            mask = label==key
            x,y = prediction[:,j][mask],truth[:,j][mask]
            xx,yy = x-x.mean(), y-y.mean()
            v = np.array([xx@xx, yy@yy, xx@yy])
            sums += v
            details.append(dict(prefix=j+1,stratum=int(key),n=len(x),pred_mean=x.mean(),
                                true_mean=y.mean(),sxx=v[0],syy=v[1],sxy=v[2],sse=((x-y)**2).sum()))
        u,v,w=sums
        outcome[str(j+1)] = dict(mse=float(np.mean((prediction[:,j]-truth[:,j])**2)),
            centered_sse=float(u+v-2*w),zero_sse=float(v),
            relative_skill=float((2*w-u)/v) if v else None,
            correlation=float(w/np.sqrt(u*v)) if u*v else None)
    return outcome,details


def run(out,root,cache,seg,labels,prep,models,future):
    meta = cd.r.m.check(cache,a.s.CACHE)
    require(digest(cache/'panel.npz')==meta['panel'],'panel')
    with np.load(cache/'panel.npz',allow_pickle=False) as x:
        panel = {k:x[k] for k in ('base','ids','low','RGB','gap')}
    ids,base = panel['ids'],panel['base']
    allowed = base=='PASS'
    plans, choices = {}, {}
    for name,r in models.items():
        site = cd.choose(r['site'])
        src = policy.triggers(r['pred'],site)
        risk = r['risk']>=.5
        conditional = cd.r.serve.pick(r['q'],site)>=.5
        choices[name] = site,dict(risk=risk, source=src, q=conditional, union=risk|src,
                                  old=risk|conditional, p_only=risk&~src, source_only=src&~risk)
        plans[name] = np.stack((site,risk,src,conditional))
    files={'initial.npz':cd.r.d.seal(out/'initial.npz',plans)}
    bank=a.physical(seg,ids)
    target=b.supplemental(labels,ids)
    require(np.array_equal(base,target['base']), 'baseline')
    truth,pairs=contrast.validate(ids,bank['counts'],target['truth'])
    y=truth=='PENETRATION'
    proof=(bank['counts']>0).reshape(336,3,9)
    gap=c.teacher(prep,PIN,ids,bank['counts'])
    result, cells, log = {},[],[]
    for name,r in models.items():
        info,tile,n=measure.metrics(r,truth,allowed,ids,bank['counts'],pairs)
        pos,rules=choices[name]
        info['gates']={}
        for kind,signal in rules.items():
            replies=cd.r.pay(signal&allowed,pos,bank)
            block=(replies[1]>0)
            info['gates'][kind]=dict(calls=int((replies[0]>=0).sum()),fixed=int((block&y).sum()),
                unsafe_pass=int((~block&allowed&y).sum()),free_pass=int((~block&allowed&(truth=='FREE')).sum()),
                contact_reject=int((block&(truth=='CONTACT')).sum()),unknown=int((base=='UNKNOWN').sum()))
        if name in future:
            info['gap'], moments = within(future[name],proof,gap)
            cells.extend(dict(model=name,**m) for m in moments)
        result[name]=info
        for key in np.ndindex(y.shape):
            log.append(dict(model=name, history=key[0],side=key[1],prefix=key[2],
                            truth=truth[key],V3=base[key],risk=r['risk'][key],tile=tile[key],
                            count_if_measured=n[key],source=int(rules['source'][key]),q=int(rules['q'][key])))
    files['actions.csv']=contrast.write(out/'actions.csv',log)
    files['moments.csv']=contrast.write(out/'moments.csv',cells)
    _,extra = paid.study(out,models,panel,bank,truth)
    files.update(extra)
    return result,files


def main(out, root, cache, seg, labels, prep, *pairs):
    models, pins, future = load(root,pairs)
    summary, files=run(out,root,cache,seg,labels,prep,models,future)
    print(dump(out/'done.json',dict(models=pins,script=digest(__file__),paid=digest(paid.__file__),
          files=files,summary=dump(out/'summary.json',summary))))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:7]),*sys.argv[7:])
