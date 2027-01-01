"""Read-only M79 replay. Arguments: M79, M10 sites, M75 split, M75 joint."""
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np


def read(job, key, expected):
    manifest = (job/'done.json').read_bytes()
    assert sha256(manifest).hexdigest() == expected
    assert sha256((job/key).read_bytes()).hexdigest() == json.loads(manifest)['files'][key]
    return np.load(job/key, allow_pickle=False)


def replay(job, site, split, joint):
    raw = (job/'done.json').read_bytes()
    p = json.loads(raw)
    report = {'source':sha256(raw).hexdigest()}
    with read(job,'direction.npz',report['source']) as z, read(site,'sites.npz',p['site']) as s:
        h,i,l,r = [z[k] for k in ('history','site_index','first','second')]
        assert np.array_equal(np.stack([h,i]), np.array(np.where(s['masks_active'])))
        assert np.array_equal(i[l],i[r]) and np.array_equal(h[l]//3,h[r]//3)
        assert np.array_equal(s['fold'][h[l]],s['fold'][h[r]])
        pos = s['upper_m'][h,:,i]<-.001
        known = pos|(s['lower_m'][h,:,i]>.001)
        valid = known[l]&known[r]
        assert np.array_equal(valid,z['known'])
        pn = valid&pos[l]&~pos[r]
        npair = valid&pos[r]&~pos[l]
        opp = np.flatnonzero(pn.any(1)&npair.any(1))
        cols = {k:np.array(p['roster'])[:,j].reshape(39,34) for j,k in enumerate(p['columns'])}
        for tag,loc in [('split',split),('geometry',joint)]:
            with read(loc,'distribution.npz',p['split' if tag=='split' else 'joint']) as src:
                addr = src[tag+'_addr']
                top = addr.argmax(-1)
                assert np.array_equal(top,cols[tag+'_site'])
                assert np.array_equal(np.exp(addr).sum(-1)>np.exp(src[tag+'_u'][:,None]),cols[tag+'_issued'])
                a,b = np.indices(top.shape)
                state = np.where(~s['masks_active'][a,top],3,
                    np.where(s['upper_m'][a,b,top]<-.001,0,np.where(s['lower_m'][a,b,top]>.001,1,2)))
                assert np.array_equal(state,cols[tag+'_state'])
        for name,rec in p['report'].items():
            scores = z[name+'_score']
            value = z[name+'_content']
            for tag in ('split','geometry'):
                top = cols[tag+'_site'].astype(int)
                assert np.array_equal(scores[a,b,top],cols[name+'_'+tag])
                matched = rec[tag]['pairs']
                j = 0
                for (h1,act,h2,_),alt in zip(p['pairs'],p['alt']):
                    if alt<0:
                        continue
                    for key,anchor in [('first',h1),('other',h2)]:
                        loc = top[anchor,act]
                        orig,post = [],[]
                        for action in (act,alt):
                            for u,v in [(h1,h2),(h2,h1)]:
                                orig.append(scores[u,action,loc])
                                post.append(orig[-1]+value[v,action,loc]-value[u,action,loc])
                        assert np.allclose(orig,matched[key][j],atol=1.e-10,rtol=0.)
                        assert np.allclose(post,matched[key+'_exchange'][j],atol=1.e-10,rtol=0.)
                    j += 1
                assert j==58
            def gaps(x):
                d = x[h[l],:,i[l]]-x[h[r],:,i[r]]
                return np.array([d[u,pn[u]].min()-d[u,npair[u]].max() for u in opp])
            x = scores[h,:,i]
            d = x[l]-x[r]
            ok = ((d>1.e-12)&pn)|((d< -1.e-12)&npair)
            row = np.array(rec['local']['reverse'])
            assert np.array_equal(opp,row[:,0])
            assert np.array_equal(((~(pn|npair))|ok).all(1)[opp],row[:,2])
            assert np.allclose(np.column_stack([gaps(scores),gaps(value),gaps(scores-2*value)]),
                               row[:,3:],atol=1.e-10,rtol=0.)
            assert ok.sum()==rec['local']['all'][3]
            def signed(arr):
                return np.where(pn,arr,-arr)
            def hits(v):
                return (signed(v)>1.e-12)&(pn|npair)
            dv = value[h[l],:,i[l]]-value[h[r],:,i[r]]
            def changes(v):
                new = hits(v)
                return [int((ok&~new).sum()),int((~ok&new).sum())]
            report[name] = [int(ok.sum()),int(row[:,2].sum()),changes(d-dv),changes(d-2*dv)]
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    replay(*map(Path,sys.argv[1:]))
