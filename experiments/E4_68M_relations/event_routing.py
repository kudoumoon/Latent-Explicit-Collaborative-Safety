"""M76. Read signed local values under a fold-specific witness density ratio."""
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.special import expit, softmax

from . import event_witness as w
from .event_witness import scale, s, ig, field
from .witness_distribution import PINS, categories
from .leverage import check, digest, seal


ARMS = ('plain', 'ratio', 'broadcast', 'geometry', 'direct', 'shifted', 'pseudo')


def tilt(q, preference):
    """Redistribute the mass of each query without filling unsupported positions."""
    logq = np.full_like(q, -np.inf)
    np.log(q, where=q>0., out=logq)
    total = q.sum(-1, keepdims=True)
    logits = np.where(total > 0., logq+preference[..., None, :], 0.)
    result = total*softmax(logits, axis=-1)
    check(np.allclose(result.sum(-1, keepdims=True), total, rtol=1.e-12, atol=0.) and
          not ((q==0.) & (result!=0.)).any(), 'mass')
    return result


def bias(name, key, design, geo):
    """Key is the four-channel per-cell projection, including the intercept."""
    shape = np.broadcast_shapes(key.shape[:-1], design.shape[:-1])
    if name == 'plain':
        return np.zeros(shape)
    if name == 'geometry':
        return np.broadcast_to(design@geo, shape)
    if name == 'shifted':
        key = np.roll(key, key.shape[-2]//2, axis=-2)
    if name == 'broadcast':
        key = np.broadcast_to(key.mean(-2, keepdims=True), key.shape)
    out = np.einsum('...it,...it->...i', key, design)
    return out if name == 'direct' else out-design@geo


def local(q, b, v):
    return (tilt(q, b)*(v-v.mean(-2, keepdims=True)).swapaxes(-2, -1)).sum((-1,-2))


def exchanges(name, q, design, geo, key, val, base, masks):
    """masks: pairs x 2 x cells. First axis of key and val is the endpoint."""
    scores = []
    for j in range(2):
        key0, v0 = key[j, :, None], val[j, :, None]
        key1 = np.where(masks[..., None], key[1-j, :, None], key0)
        v1 = np.where(masks[..., None], val[1-j, :, None], v0)
        b0 = bias(name, key0, design[:, None], geo)
        b1 = bias(name, key1, design[:, None], geo)
        scores.append(base[j, :, None, None]+np.stack([
            local(q[:, None], b1, v0), local(q[:, None], b0, v1),
            local(q[:, None], b1, v1)], -1))
    return np.stack(scores, -1)


def pair_inputs(z, truth):
    h, a, k, b = z['swaps'].T
    check(np.array_equal(a, b), 'paired action')
    two = field.region_masks(truth[h, a], truth[k, a], z['swaps'])[:, :2]
    good = np.flatnonzero(z['alt'] >= 0)
    _, four = field.labels(truth, np.ones((39,1560), bool), z['swaps'], z['alt'], good)
    check(len(two)==90 and len(good)==58 and four.any(-1).all(-1).sum()==55, 'pairs')
    return (np.concatenate([h, h[good], h[good]]), np.concatenate([k, k[good], k[good]]),
            np.concatenate([a, a[good], z['alt'][good]]), np.concatenate([two, four, four]))


def score_pairs(name, q, design, geo, keys, grid, beta, base, pairs, valid, saved):
    h, k, a, masks = pairs
    sel = np.flatnonzero(valid[h])
    h, k, a, masks = h[sel], k[sel], a[sel], masks[sel]
    check(valid[k].all() and np.array_equal(q[h,a], q[k,a]) and
          np.array_equal(design[h,a], design[k,a]), 'same pose and query')
    key = np.stack([keys[h], keys[k]])
    value = grid@beta
    val = np.stack([value[h], value[k]])
    b = np.stack([base[h,a], base[k,a]])
    saved[sel] = exchanges(name, q[h,a], design[h,a], geo, key, val, b, masks)


def learn(z, truth, g, kernel, fake, grid, src, pairs):
    y, pos = z['active_block'], truth==0
    q = kernel[...,1:].swapaxes(-2,-1)
    q = q/(1.+q.sum(-1, keepdims=True))
    check(np.allclose(q.sum(-1), g[...,-3:], atol=1.e-8, rtol=0.), 'query mass')
    n, a, m = pos.shape
    area = np.full((n,m), 1./m)
    fits = {k:[] for k in ('selector', *ARMS)}
    z['top'] = src['split_addr'].argmax(-1)
    z['issued'] = np.exp(src['split_u'][:,None]-np.logaddexp(src['split_u'][:,None],
                                                  np.logaddexp.reduce(src['split_addr'],axis=-1))) < .5
    for name in ARMS:
        z['score_'+name] = np.full(y.shape, np.nan)
        z['exchange_'+name] = np.full((len(pairs[0]),2,3,2), np.nan)
    for f in range(4):
        va = z['fold']==f
        tr = ~va
        check(not np.intersect1d(z['family'][tr],z['family'][va]).size, 'fold overlap')
        x, norm = scale.features(g, g[...,:0], tr)
        cut = x.shape[-1]
        selnorm = src[f'split_norm_{f}']
        check(np.allclose(norm, selnorm[:-1], atol=1.e-10, rtol=0.) and
              np.isclose(selnorm[-1], np.sqrt(np.einsum('hij,hij->h',grid,grid)[tr].mean()/m)),
              'training normalization')
        # Reapply this outer fold on every row. No other fold's weights enter this fit.
        coef = src[f'split_coef_{f}']
        mat = coef[cut+1:].reshape(-1,4)
        keys = grid@(mat[1:]/selnorm[-1])+mat[0]
        check(np.allclose(bias('direct',keys[va,None],kernel[va],None)-np.log(m),
                          src['split_addr'][va], atol=1.e-9, rtol=0.), 'selector replay')
        geo, diag = w.fit(np.ones((tr.sum(),m,1)), x[tr], area[tr], kernel[tr], y[tr], pos[tr], 'split')
        z[f'selector_{f}'] = geo
        fits['selector'].append(diag)
        geo = geo[cut+1:]
        for name in ARMS:
            design = fake if name=='pseudo' else kernel
            b = bias(name, keys[:,None], design, geo)
            weights = tilt(q,b)
            # Equivalent to applying the weights to spatially centered grid rows.
            centered = weights-weights.mean(-1, keepdims=True)
            pooled = (centered.reshape(n,a*3,m)@grid).reshape(n,a,-1)
            inputs, norms = scale.features(g, pooled, tr)
            beta, diag = s.fit(inputs[tr], y[tr], None)
            fits[name].append(diag)
            z[f'{name}_coef_{f}'] = beta
            z[f'{name}_norm_{f}'] = norms
            score = z['score_'+name]
            score[va] = inputs[va]@beta
            base = x@beta[:cut]
            proj = beta[cut:].reshape(3,-1).T/norms[-1]
            pred = base[va]+local(q[va], b[va], (grid[va]@proj)[:,None])
            check(np.allclose(pred, score[va], atol=1.e-9,rtol=0.), 'score projection')
            score_pairs(name,q,design,geo,keys,grid,proj,base,pairs,va,z['exchange_'+name])
            print(f,name,diag,flush=True)
            del inputs, pooled, centered, weights
    check(np.allclose(z['score_plain'],z['plain'],atol=1.e-5,rtol=0.) and
          np.array_equal(z['score_plain']>=0.,z['plain']>=0.), 'plain mismatch')
    return fits

def main(out, data, core, cache, taps, site, split):
    torch.set_num_threads(3)
    z, truth, g, kernel, fake, grid, _ = w.inputs(out, data, core, cache, taps, site)
    pairs = pair_inputs(z, truth)
    with ig.pp.artifact(out, split, PINS['split'], 'distribution.npz') as src:
        check(all(np.array_equal(v,src[k]) for k,v in z.items()), 'unaltered inputs')
        fits = learn(z, truth, g, kernel, fake, grid, src, pairs)
    h, k, a, masks = pairs
    z['counts'] = masks.sum(-1)
    z['hit'] = np.take_along_axis(truth,z['top'][...,None],axis=-1)[...,0]==0
    check((z['hit'] & z['issued']).sum()==72, 'split address replay')
    roster = []
    for i,j in np.ndindex(z['plain'].shape):
        row = [i,j,int(z['family'][i]),int(z['fold'][i])]
        row.extend(int(z[key][i,j]) for key in ('active_block','fixed_block','contact','baseline',
                                                  'reference','top','issued','hit'))
        roster.append(row+[float(z['plain'][i,j]), *[float(z['score_'+key][i,j]) for key in ARMS]])
    report = {}
    for name in ARMS:
        score = z['score_'+name]
        pre = np.stack([score[h,a],score[k,a]],-1)
        post = z['exchange_'+name]
        effect = .5*(pre[:,0,None,None]-pre[:,1,None,None]-post[...,0]+post[...,1])
        check(np.max(abs(effect[~masks.any(-1)]))<1.e-9, 'empty area')
        good = masks[90:148].any(-1).all(-1)
        summaries = []
        for path in range(3):
            (p,n),(b,c) = effect[90:148,:,path].T, effect[148:,:,path].T
            strict = p-np.maximum.reduce([abs(b),abs(c),abs(n)])
            summaries.append(s.stats(strict[good], z['family'][h[90:148][good]]))
        y = z['active_block']
        yes = score>=0.
        report[name] = dict(alarm=categories(z,yes), extra=categories(z,yes & ~z['baseline']),
                            joint=int((yes & z['hit'] & z['issued']).sum()), strict=summaries,
                            brier=float(np.mean((expit(score)-y)**2)),
                            nll=float(np.mean(np.logaddexp(0.,score)-y*score)),
                            after=post.tolist())
        print(name, report[name]['alarm'], report[name]['joint'],flush=True)
    check(all(np.isfinite(v).all() for v in z.values()), 'finite')
    sha = w.save(out,'routing.npz',**z)
    seal(out, files={'routing.npz':sha}, inputs=digest(data/'done.json'), core=w.PARENT,
         taps=w.bs.CACHE, site=ig.pp.SITE, cache=scale.CACHE, split=PINS['split'],
         script=digest(Path(__file__)), fits=fits, arms=list(ARMS), roster=roster,
         pairs=np.stack([h,k,a,*z['counts'].T],1).tolist(), report=report,
         scope='F3 fold-excluded development only. No movement, no physical decision.')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
