"""M79. Single-history surface hazards with paired supervision only during fitting."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from . import pair_consequence as pc
from .fixed_pair import PARENT
from .witness_distribution import PINS, categories
from .pair_consequence import w, transport_basis, check

ARMS = ('independent', 'repeat', 'direction', 'geometry', 'rgbd', 'broadcast', 'shifted', 'pseudo')


def loss(v, l, r, t, valid, mode):
    check(mode in ('independent', 'repeat', 'direction'), 'objective')
    x, y = v[l], v[r]
    a, b = (t & 1) > 0, t > 1
    flip = (a != b) & valid
    mass = valid.sum()
    mult = valid.astype(float)
    if mode == 'repeat':
        mult += flip
    cost = mult * (np.logaddexp(0., x) - a*x + np.logaddexp(0., y) - b*y)
    dx, dy = mult*(expit(x)-a), mult*(expit(y)-b)
    if mode == 'direction':
        sign = np.where(a, 1., -1.)
        wrong = (y-x)*sign
        cost += flip*np.logaddexp(0., wrong)
        d = flip*sign*expit(wrong)
        dx -= d
        dy += d
    grad = np.zeros_like(v)
    np.add.at(grad, l, dx)
    np.add.at(grad, r, dy)
    return cost.sum()/mass, grad/mass


def objective(theta, end, *args):
    cost, d = loss(pc.potential(theta, end), *args)
    penalty = theta.copy()
    penalty[0] = 0.
    return cost+.0005*(penalty@penalty), pc.gradient(d, end)+.001*penalty


def fit(end, *args):
    result = minimize(objective, np.zeros(pc.width(end)), args=(end, *args),
                      jac=True, method='L-BFGS-B',
                      options=dict(maxiter=600, maxcor=20, gtol=1.e-8, ftol=1.e-13))
    err = float(abs(result.jac).max())
    check(result.success and err < 1.e-6 and np.isfinite(result.x).all(), str((result.message,err)))
    return result.x, [int(result.nit), err, float(result.fun)]


def map_scores(coef, scale, g, x, q):
    """Read an entire grid of public features. No label, membership mask or paired history."""
    cut = g.shape[-1]+1
    geom = coef[0]+((g-scale[:-2])/scale[-2])@coef[1:cut]
    table = coef[cut:].reshape(x.shape[-1], q.shape[-1])/scale[-1]
    value = np.einsum('hit,hait->hai', x@table, q)
    return geom+value, value


def selected(grid, top):
    return np.take_along_axis(grid, top[..., None], axis=-1)[..., 0]


def local_stats(score, content, l, r, t, valid, group):
    gap = score[l]-score[r]
    hgap = content[l]-content[r]
    orient = np.where(t == 1, gap, -gap)
    active = valid & ((t == 1) | (t == 2))
    pn, np_ = (t == 1) & valid, (t == 2) & valid
    joint = pn.any(1) & np_.any(1)
    err = ((expit(score[l])-((t & 1)>0))**2+(expit(score[r])-(t>1))**2)/2.
    def part(s):
        cur = valid & s
        f = active & s
        d = orient[f]
        return [int(cur.sum()), float(err[cur].sum()), int(f.sum()),
                int((d > 1.e-12).sum()), int((abs(d) <= 1.e-12).sum()),
                float(np.logaddexp(0., -d).sum())]
    def margins(x, i):
        return float(x[i,pn[i]].min()-x[i,np_[i]].max())
    rows = [[int(i), int(group[i]), int((orient[i,active[i]] > 1.e-12).all()),
             margins(gap,i), margins(hgap,i), margins(gap-2*hgap,i)] for i in np.flatnonzero(joint)]
    check(len(rows) == 200 and active.sum() == 5160, 'reverse comparisons')
    return dict(all=part(True), original=part(np.arange(t.shape[1])==0),
                by_state=[part(t==j) for j in range(4)],
                parts=[[int(j),*part(group[:,None]==j)] for j in np.unique(group)], reverse=rows)


def matched(score, content, top, swaps, alt):
    h, a, k, b = swaps.T
    check(np.array_equal(a,b), 'action pairing')
    good = alt >= 0
    v = selected(score,top)
    hist = v[h,a]-v[k,a]
    h, a, k, b = h[good], a[good], k[good], alt[good]
    def four(s, addr):
        def at(u,j):
            return s[u,j,top[u,j] if addr is None else addr]
        return np.stack([at(h,a),at(k,a),at(h,b),at(k,b)],1)
    result = dict(history=hist.tolist())
    for name, addr in [('own',None), ('first',top[h,a]), ('other',top[k,a])]:
        z = four(score,addr)
        result[name] = z.tolist()
        if addr is not None:
            c = four(content,addr)
            result[name+'_exchange'] = (z-c+c[:,[1,0,3,2]]).tolist()
    return result


def events(z, top, issued, status, score, content):
    v = selected(score,top)
    yes = v >= 0.
    hit = (status == 0) & issued
    y = z['active_block']
    err = (expit(v)-y)**2
    def count(mask):
        return categories(z, yes & mask)
    return dict(alarm=count(True), extra=count(~z['baseline']),
                pending=count(~z['baseline'] & ~z['reference']), original=count(np.arange(34)==0),
                extra_original=count(~z['baseline'] & (np.arange(34)==0)),
                joint=int((yes & hit).sum()), brier=float(err.mean()),
                parts=[[int(j),float(err[z['family']==j].mean())] for j in np.unique(z['family'])],
                pairs=matched(score, content, top, z['swaps'], z['alt']))

def main(out, data, core, cache, taps, site, split, joint, parent):
    torch.set_num_threads(3)
    z, truth, _, query, fake, hidden, rgbd = w.inputs(out, data, core, cache, taps, site)
    _, public = w.ir.public_inputs(data)
    public = {k:v[:39] for k,v in public.items()}
    bank = transport_basis.build(dict(public,valid=public['z']>0.),torch.device('cpu'))
    gap = bank.gap.numpy().astype(float)
    mask = np.broadcast_to(bank.available.numpy()[:,None],gap.shape)
    geom = np.concatenate([np.where(mask,np.arcsinh(gap/.20),0.),mask],axis=-1)
    h, i = np.where(truth[:,0]!=3)
    l, r = pc.edges(h,i)
    y = truth[h,:,i]
    t = (y[l]==0).astype(int)+2*(y[r]==0)
    valid = (y[l]<2)&(y[r]<2)
    group = z['family'][h[l]]
    fold = z['fold'][h]
    state = dict(history=h,site_index=i,first=l,second=r,pair_state=t,known=valid,fold=fold,group=group)
    with w.ig.pp.artifact(out,parent,PARENT,'paired.npz') as old:
        check(all(np.array_equal(v,old[k]) for k,v in state.items()), 'M77 roster')
        expected = old['independent']
        for f in range(4):
            for key in (f'independent_{f}',f'independent_scale_{f}'):
                state[key] = old[key]
    check(np.array_equal(query[h[l],:,i[l]],query[h[r],:,i[r]]) and
          np.array_equal(fold[l],fold[r]), 'matching')
    headers = ['history','action','group','fold','active','fixed','contact','baseline','reference','direct']
    rows = []
    hh, aa = np.indices(z['active_block'].shape)
    rows.extend([hh,aa,z['family'][:,None],z['fold'][:,None],z['active_block'],z['fixed_block'],
                 z['contact'],z['baseline'],z['reference'],(truth==0).any(-1)])
    selectors = {}
    for tag, block, folder in [('split','split',split),('geometry','joint',joint)]:
        with w.ig.pp.artifact(out,folder,PINS[block],'distribution.npz') as src:
            check(all(np.array_equal(src[k],v) for k,v in z.items()), 'M75 roster')
            address = src[tag+'_addr']
            top = address.argmax(-1)
            issued = np.logaddexp.reduce(address,axis=-1) > src[tag+'_u'][:,None]
        status = selected(truth,top)
        if tag == 'split':
            check(((status==0)&issued).sum()==72,'M75 split')
        else:
            check(np.array_equal(top,top[::3].repeat(3,0)), 'geometry address depends on history')
        selectors[tag] = top,issued,status
        rows.extend([top,issued,status,mask[hh,aa,top].sum(-1)])
        headers.extend([tag+'_'+key for key in ('site','issued','state','available')])
    report, fits = {}, {}
    g = geom[h,:,i]
    for name in ARMS:
        q = fake if name=='pseudo' else query
        if name=='geometry':
            x = hidden[...,:0]
        elif name=='rgbd':
            x = rgbd
        elif name=='shifted':
            x = np.roll(hidden,780,axis=1)
        elif name=='broadcast':
            x = np.broadcast_to(hidden.mean(1,keepdims=True),hidden.shape)
        else:
            x = hidden
        raw = x[h,i]
        design = q[h,:,i]
        scores = np.full(truth.shape,np.nan)
        content = np.full_like(scores,np.nan)
        fits[name] = []
        for f in range(4):
            tr, va = fold!=f, z['fold']==f
            check(not np.intersect1d(z['family'][va],z['family'][~va]).size, 'family split')
            pair = tr[l]
            idx = tr.cumsum()-1
            end, stats = pc.standard(g,raw,design,tr)
            if name == 'independent':
                coef = state[f'independent_{f}']
                check(np.allclose(stats,state[f'independent_scale_{f}'][0],atol=1.e-12,rtol=0.),'M77 scale')
            else:
                coef, diag = fit(pc.restricted(end,tr),idx[l[pair]],idx[r[pair]],
                                 t[pair],valid[pair],'repeat' if name=='repeat' else 'direction')
                state[f'{name}_{f}'] = coef
                state[f'{name}_scale_{f}'] = stats
                fits[name].append(diag)
                print(f,name,diag,flush=True)
            scores[va], content[va] = map_scores(coef,stats,geom[va],x[va],q[va])
            check(np.allclose(scores[h[~tr],:,i[~tr]],pc.potential(coef,pc.restricted(end,~tr)),
                              atol=1.e-9,rtol=0.),'full grid scoring')
        local = scores[h,:,i]
        if name=='independent':
            check(np.allclose(expit(local[l]),expected[...,1]+expected[...,3],atol=1.e-10,rtol=0.)
                  and np.allclose(expit(local[r]),expected[...,2]+expected[...,3],atol=1.e-10,rtol=0.),'M77')
        state[name+'_score'] = scores
        state[name+'_content'] = content
        report[name] = dict(local=local_stats(local,content[h,:,i],l,r,t,valid,group))
        for tag,(top,issued,status) in selectors.items():
            v = events(z,top,issued,status,scores,content)
            report[name][tag] = v
            headers.append(name+'_'+tag)
            rows.append(selected(scores,top))
            print(name,tag,v['alarm'],v['extra'],flush=True)
        del x, raw
    check(all(np.isfinite(x).all() for x in state.values()), 'finite')
    roster = np.stack(np.broadcast_arrays(*rows),-1).reshape(-1,len(headers))
    sha = w.save(out,'direction.npz',**state)
    w.seal(out,files={'direction.npz':sha},inputs=w.digest(data/'done.json'),core=w.PARENT,
           taps=w.bs.CACHE,site=w.ig.pp.SITE,cache=w.scale.CACHE,parent=PARENT,
           split=PINS['split'],joint=PINS['joint'],script=w.digest(Path(__file__)),
           fits=fits,columns=headers,roster=roster.tolist(),report=report,
           pairs=z['swaps'].tolist(),alt=z['alt'].tolist(),
           scope='F3 development. Single-history scores at frozen public addresses, no decisions.')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
