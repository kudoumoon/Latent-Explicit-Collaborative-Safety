"""M86. Learn the contribution of co-located support, using frozen M23 histories."""
import json
from pathlib import Path
import sys

import numpy as np

from . import source_game as sg, event_integral as ig
from .leverage import check, load, pinned, digest, seal, SEEDS, ARMS, OWNER
from .signature_targets import save

R = 32


def read(out, model, ref, density, owner):
    pins = sg.last.lev.fs.PINS
    check(pinned(out, density) == sg.last.os.op.al.transfer.PINS['density'], 'density')
    info = json.loads((density/'done.json').read_bytes())
    with load(out, owner, OWNER) as o:
        ids = o['ids']
        keep = ~o['linked']
        z = {k:o[k][keep] for k in ('ids','fold','component','active_block','fixed_block',
                                    'y','contact')}
        check(keep.sum()==89 and not np.intersect1d(o['component'][~keep],z['component']).size
              and len(np.unique(z['component']))==21 and z['active_block'].sum()==111
              and np.array_equal(z['y'],z['active_block']|z['fixed_block']), 'split')
    arms = {}
    with load(out, model, pins['model']) as m, load(out, ref, pins['fit']) as t:
        check(np.array_equal(m['ids'], ids) and np.array_equal(np.flatnonzero(t['eligible']), ids)
              and np.array_equal(z['fold'],t['fold'][ids[keep]]), 'aligned')
        src = np.stack([t[f'source_{s}'][ids] for s in SEEDS])
        fixed = t['fixed_prob'][ids]
        z.update(fixed=fixed[keep],valid=t['valid_site'][ids[keep]])
        for arm in ARMS:
            hit = sg.last.final_hits(m, t, ids, arm)
            face = t[arm+'__hit'][ids].any(-1)
            law = []
            for seed in SEEDS:
                v,b = sg.last.lev.pl.ch.sh.read_law(density, info, f'{arm}_{seed}', t['fold'])
                law.append((v[ids],b[ids]))
            risk, alarm = sg.cs.estimate([hit]*3,src,law,fixed,face)
            check(np.max(abs(risk-m[arm+'_risk'])) <= 1.e-6 and np.array_equal(alarm,m[arm])
                  and not (hit[keep] & ~z['valid'][:,None]).any(), 'replay '+arm)
            arms[arm] = hit[keep]
            z['m23_'+arm] = alarm[keep]
            z['face_'+arm] = face[keep]
    z['protect'] = (z['fixed']>=.5) | z['face_hy']
    z['gate'] = ~z['protect'] & (arms['hy'] | arms['geometry']).any(2)
    check(not (z['protect'] & ~z['m23_hy']).any(), 'protected alarm')
    return z, arms, src[:,keep].transpose(1,0,2).astype(float)


def overlap(hist, prior, valid, first, other):
    """Intervene only on the site correspondence between two binary fields."""
    ix = np.flatnonzero(valid)
    check(len(ix)>0 and not ((first|other) & ~valid).any(), 'invalid site')
    order = ix[np.argsort(prior[ix], kind='stable')]
    bins = np.array_split(order, 32)
    n = np.array([len(b) for b in bins])
    def counts(mask):
        return np.stack([mask[:,b].sum(1) for b in bins],-1)
    h, g = counts(first), counts(other)
    e = np.sum((h*g)/np.maximum(n,1),-1)
    cap = np.minimum(h,g).sum(-1)
    floor = np.maximum(h+g-n,0).sum(-1)
    draws = [(first & other).sum(1)]
    for seed in range(8601,8601+R):
        rng = np.random.default_rng([seed,int(hist)])
        perm = np.concatenate([rng.permutation(b) for b in bins])
        draws.append((first[:,perm] & other[:,order]).sum(1))
    draws = np.stack(draws,1)
    check((floor<=e+1.e-10).all() and (cap>=e-1.e-10).all() and
          (draws>=floor[:,None]).all() and (draws<=cap[:,None]).all(), 'overlap bounds')
    return dict(draw=draws, expected=e, cap=cap, floor=floor, n=n, h=h, g=g)


def design(z, arms, src):
    blocks = {}
    for name, hit in arms.items():
        peaks = (hit[:,:,None]*src[:,None]).max(-1)
        blocks[name] = np.concatenate((peaks,np.log1p(hit.sum(-1))[...,None]),axis=2)
    geo = blocks['geometry']
    fixed = z['fixed'][...,None]
    x = {key:np.concatenate([fixed,blocks[key]],-1) for key in ('geometry','hy')}
    for name, key in [('hy','joint'), ('shifted','shift')]:
        stats = [overlap(h,prior.mean(0),v,f,g) for h,prior,v,f,g in
                 zip(z['ids'],src,z['valid'],arms[name],arms['geometry'],strict=True)]
        o = {k:np.stack([s[k] for s in stats]) for k in stats[0]}
        z.update({key+'_'+k:v for k,v in o.items()})
        baseline = np.concatenate([fixed,geo,blocks[name],o['expected'][...,None],
                                   o['cap'][...,None]],-1)
        x[key+'_base'] = baseline
        residual = o['draw']-o['expected'][...,None]
        def add(d):
            return np.concatenate([baseline,d[...,None]],-1)
        x[key] = add(residual[...,0])
        if name=='hy':
            for k in range(R):
                x['rand'+str(k)] = add(residual[...,k+1])
    return x


def fit(z,x):
    fold = z['fold']
    y = z['y']
    valids = z['gate']
    specs = {k:(k,valids,y) for k in x}
    for variant,rows,label in [('all',np.ones_like(y),y),('active',valids,z['active_block'])]:
        for name in ['joint','joint_base']:
            specs[variant+'_'+name] = (name,rows,label)
    score = {k:np.full(y.shape,np.nan) for k in specs}
    for k in ['zero']+['frozen'+str(i) for i in range(R)]:
        score[k] = np.full(y.shape,np.nan)
    parameters,logs = {},{}
    for f in range(4):
        test = fold==f
        check(test.any() and not np.intersect1d(z['component'][test],
                                                 z['component'][~test]).size,'fold')
        for arm,(key,scope,label) in specs.items():
            tr = scope & ~test[:,None]
            check(len(np.unique(label[tr]))==2,'training variation')
            coef, info = ig.fit(x[key][tr],label[tr])
            parameters.setdefault(arm,[]).append(coef)
            logs.setdefault(arm,[]).append([int(tr.sum()),int(label[tr].sum()),*info])
            def predict(design):
                return coef[0] + design[test] @ coef[1:]
            score[arm][test] = predict(x[key])
            if arm=='joint':
                score['zero'][test] = coef[0] + x['joint_base'][test] @ coef[1:-1]
                for i in range(R):
                    score['frozen'+str(i)][test] = predict(x['rand'+str(i)])
    check(all(np.isfinite(v).all() for v in score.values()), 'incomplete fit')
    return score, {k:np.stack(v) for k,v in parameters.items()}, logs


def main(out, model, ref, density, owner):
    z,arms,src = read(out,model,ref,density,owner)
    x = design(z,arms,src)
    score,params,logs = fit(z,x)
    key = 'predictions.npz'
    sha = save(out,key,**z,**{'coef_'+k:v for k,v in params.items()},
               **{'logit_'+k:v for k,v in score.items()},
               **{'design_'+k:v for k,v in x.items() if not k.startswith('rand')})
    # Public row format only includes the common prediction opportunity set.
    h,a = np.nonzero(z['gate'])
    cols = ['ids','fold','component','y','fixed_block','active_block','contact',
            'm23_hy','m23_geometry','m23_shifted','joint_cap','joint_floor','joint_expected']
    rows = {k:(z[k][h] if z[k].ndim==1 else z[k][h,a]).tolist() for k in cols}
    rows.update(action=a.tolist(),draw=z['joint_draw'][h,a].tolist())
    roster = {k:z[k].astype(int).tolist() for k in cols[:10]+['protect','gate']}
    logits = {k:v[h,a].tolist() for k,v in score.items()}
    seal(out, files={key:sha}, script=digest(Path(__file__)), model=pinned(out,model),
         fit=pinned(out,ref), density=pinned(out,density),owner=OWNER,roster=roster, rows=rows,
         logits=logits, params={k:v.tolist() for k,v in params.items()}, logs=logs,
         scope='Asset-disjoint from F3. Development only. All 34 candidates, fixed protection.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
