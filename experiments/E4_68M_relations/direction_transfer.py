"""M80. Frozen first-site proposals and surface readouts on the complete dev panel."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logsumexp
import torch

from . import single_direction as sd
from .single_direction import w, PINS, transport_basis, check
from .leverage import pinned, digest, seal

PARENT = '5fe0f0a8de700f109d0be1eb2aa826b9dc1b9847e35fc2b040685fbd22ec3832'
MAIN = ('independent', 'repeat', 'direction')
TAGS = ('split', 'geometry')


def nominate(x, q, valid, selector):
    mat, unknown = selector
    key = mat[0] + x@mat[1:]
    logits = np.einsum('ait,it->ai',q,key)-np.log(1560.)
    check(valid.any(), 'empty reference')
    logits[:,~valid] = -np.inf
    return logits.argmax(1), logsumexp(logits,axis=1)>unknown


def features(public):
    z = public['z'][:,[44,36,24,48]].astype(float).reshape(-1,4,1560,1)
    rgb = public['rgb'][:,[44,36,24,48]].astype(float).reshape(-1,4,1560,3)/255.
    valid = (z[:,:-1]>0.) & (z[:,-1:]>0.)
    raw = np.concatenate([rgb,np.arcsinh(z/.20)],-1)
    return np.concatenate([(raw[:,:-1]-raw[:,-1:])*valid,valid],-1).transpose(0,2,1,3).reshape(-1,1560,15)


def load_models(out, split, joint, prev):
    selectors, readers = {}, {}
    for name, block, folder in zip(TAGS,('split','joint'),(split,joint)):
        with w.ig.pp.artifact(out,folder,PINS[block],'distribution.npz') as src:
            for f in range(4):
                coef = src[f'{name}_coef_{f}']
                # M75 uses 51 public geometry covariates plus intercept in the event branch.
                mat = coef[53:].reshape(-1,4).copy()
                if name=='split':
                    mat[1:] /= src[f'{name}_norm_{f}'][-1]
                check(len(mat)==(6145 if name=='split' else 1), 'selector dimensions')
                selectors[name,f] = (mat,coef[52])
    with w.ig.pp.artifact(out,prev,PARENT,'direction.npz') as src:
        for name in sd.ARMS:
            for f in range(4):
                scale = src[f'{name}_scale_{f}']
                readers[name,f] = src[f'{name}_{f}'],scale[0] if name=='independent' else scale
    return selectors,readers


def score_one(x, valid, q, alt, g, rgbd, selectors, readers, fold):
    # The outputs are evaluated only at externally nominated locations.
    no_content = x[:,:0]
    u = x.mean(0,keepdims=True)
    moved = np.roll(np.flatnonzero(valid),int(valid.sum())//2)
    shift = np.full(len(valid),-1)
    shift[valid] = moved
    avg = x[valid].mean(0)
    result = {}
    for tag in TAGS:
        top, issued = nominate(x if tag=='split' else no_content, q, valid, selectors[tag,fold])
        check(valid[top].all(), 'invalid nomination')
        result[tag+'_site'] = top
        result[tag+'_issued'] = issued
        idx = np.arange(len(q))
        at = g[idx,top]
        result[tag+'_paths'] = at[:,at.shape[1]//2:].sum(-1)
        for name in sd.ARMS:
            coef, stats = readers[name,fold]
            cut = at.shape[1]+1
            geo = coef[0]+((at-stats[:-2])/stats[-2])@coef[1:cut]
            mat = coef[cut:].reshape(-1,4)/stats[-1]
            kernel = (alt if name=='pseudo' else q)[idx,top]
            def apply(v):
                return geo + (kernel*(v@mat)).sum(-1)
            key = name+'_'+tag
            if name=='geometry':
                result[key] = geo
            elif name=='rgbd':
                result[key] = apply(rgbd[top])
            elif name=='shifted':
                result[key] = apply(x[(top+780)%1560])
            elif name=='broadcast':
                result[key] = apply(u)
            else:
                result[key] = apply(x[top])
            if name in MAIN:
                result[key+'_off'] = geo
                result[key+'_mean'] = apply(avg)
                result[key+'_roll'] = apply(x[shift[top]])
    return result


def categories(z, yes):
    a,f,t = (z[k] for k in ('active_block','fixed_block','contact'))
    check(a.shape==f.shape==t.shape==yes.shape and not ((a|f)&t).any(),'category layout')
    return [int((yes&m).sum()) for m in (a&~f, a&f, ~a&f, ~(a|f|t), t)]


def evaluate(z, scores, rows):
    sub = {k:v[rows] for k,v in z.items()}
    report = {}
    for name,score in scores.items():
        v = score[rows]
        fired = v>=0.
        loss = (expit(v)-sub['active_block'])**2
        def counts(keep):
            return categories(sub,fired&keep)
        available = ~sub['baseline']
        entry = dict(alarm=counts(True),extra=counts(available),original=counts(np.arange(34)==0),
                     extra_original=counts(available & (np.arange(34)==0)),
                     joint_gap=counts(available & ~sub['reference']),brier=float(loss.mean()),
                     components=[[int(j),float(loss[sub['component']==j].mean())]
                                 for j in np.unique(sub['component'])])
        if name!='plain':
            tag = name.split('_')[1]
            entry['issued_alarm'] = counts(sub[tag+'_issued'])
            if len(name.split('_'))==3:
                on = scores[name.rsplit('_',1)[0]][rows]>=0.
                entry['on_only'] = categories(sub,on & ~fired)
                entry['off_only'] = counts(~on)
        report[name] = entry
    return report

def main(out,data,core,cache,taps,split,joint,prev,moment,cap,*batches):
    torch.set_num_threads(3)
    check(pinned(out,cache)==w.scale.CACHE and pinned(out,taps)==w.bs.CACHE,'caches')
    c = json.loads((cache/'done.json').read_bytes())
    pins = [digest(cap/'done.json'),*(pinned(out,d) for d in batches)]
    check(c['data']==digest(data/'done.json') and c['pins']==pins, 'source')
    selectors,readers = load_models(out,split,joint,prev)
    old = json.loads((prev/'done.json').read_bytes())
    meta = json.loads((taps/'done.json').read_bytes())
    ids, full = w.ir.public_inputs(data)
    public = {k:v[ids] for k,v in full.items()}
    del full
    with w.ig.pp.artifact(out,core,w.PARENT,'physical.npz') as src:
        z = {k:src[k] for k in ('ids','component','fold','active_block','fixed_block','contact',
                                  'y','linked','baseline','reference','plain')}
    check(np.array_equal(z['ids'],ids) and np.array_equal(z['y'],z['active_block']|z['fixed_block'])
          and z['linked'].sum()==73 and z['linked'][:39].all(),'population')
    check(all(len(np.unique(z['fold'][z['component']==g]))==1 for g in np.unique(z['component']))
          and not np.intersect1d(z['component'][:39],z['component'][~z['linked']]).size,'asset isolation')
    action = public['action']
    fake = w.s.motions(action,True)[...,1:]
    valid = (public['z'][:,48]>0).reshape(len(ids),-1)
    for key,x in [('ids',ids),('action',action),('fake',fake),('valid',valid)]:
        file = key+'.npy'
        check(digest(cache/file)==c['files'][file] and np.array_equal(np.load(cache/file),x),key)
    sensor = dict(public,valid=public['z']>0.)
    obs = w.ap.ray_motion.estimate(sensor)
    q, alt = w.queries(obs,action), w.queries(obs,fake)
    paths = transport_basis.build(sensor,torch.device('cpu'))
    rgbd = features(public)
    check(np.array_equal(rgbd[:39],w.ap.measured({k:v[:39] for k,v in public.items()})),'rgbd')
    def raw():
        for j in range(39):
            key = f'{j:03d}.pt'
            yield ids[j],w.s.hidden(w.field.core_taps.read(taps/key,meta['files'][key],meta['shape'][1:]))
        for h,buf in w.ir.stream(ids[39:],(cap,*batches)):
            yield h,w.s.hidden(buf[0])
    rows = []
    for j,(h,x) in enumerate(raw()):
        check(ids[j]==h,'row order')
        gap = paths.gap[j].numpy().astype(float)
        mask = np.broadcast_to(paths.available[j].numpy()[None],gap.shape)
        g = np.concatenate([np.where(mask,np.arcsinh(gap/.20),0.),mask],axis=-1)
        rows.append(score_one(x,valid[j],q[j],alt[j],g,rgbd[j],selectors,readers,z['fold'][j]))
        if j==38:
            expected = np.array(old['roster']).reshape(39,34,-1)
            for k in rows[0]:
                if k not in old['columns']:
                    continue
                a = expected[:,:,old['columns'].index(k)]
                b = np.stack([u[k] for u in rows])
                check(np.allclose(a,b,rtol=0.,atol=1.e-9) and np.array_equal(a>=0.,b>=0.),k)
            print('F3 replay passed',flush=True)
        if j%15==0:
            print(j,flush=True)
    check(len(rows)==162,'all histories')
    z.update({k:np.stack([u[k] for u in rows]) for k in rows[0]})
    z['valid_count'] = valid.sum(1)
    z['changed_query'] = (action!=fake).any(-1)
    score_names = ['plain']+[k for k in rows[0] if not k.endswith(('_site','_paths','_issued'))]
    scores = {k:z[k] for k in score_names}
    check(len(scores)==35 and all(np.isfinite(v).all() for v in z.values()), 'coverage')
    outside = ~z['linked']
    extra = z['linked'] & (np.arange(len(ids))>=39)
    report = {k:evaluate(z,scores,v) for k,v in [('extra',extra),('outside',outside)]}
    with w.ig.pp.artifact(out,moment,w.field.eh.M64,'predictions.npz') as src:
        state = {k:src[k] for k in ('ids','component','fold','active_block','fixed_block','contact',
                                      'y','linked','group','base','pre')}
        check(all(np.array_equal(z[k][outside],v) for k,v in state.items() if k in z),'M64 roster')
    aux = {k:v[outside] for k,v in scores.items()}
    rank = w.s.es.equal_length(state,action[outside],aux)
    i,j,a,use = w.ig.relative_events.pairs(state['group'],state['component'],state['fold'],
                                           state['linked'],action[outside],
                                           dict(danger=state['y'],fixed=state['fixed_block']))
    i,j,a = i[use],j[use],a[use]
    check(len(i)==180 and rank['plain'][-1]==74,'transfer comparisons')
    quiet = ~state['base'] & ~state['pre']
    for name,v in aux.items():
        d = v[i,a]-v[j,a]
        report['outside'][name].update(history=[int((d>0.).sum()),int((d==0.).sum()),len(d)],
                                       action=rank[name],quiet=categories(state,quiet & (v>=0.)))
    z.update(outside_quiet=quiet,history_pairs=np.stack([i,j,a],axis=1),action=action)
    sha = w.save(out,'transfer.npz',**z)
    values = ['ids','component','fold','active_block','fixed_block','contact','baseline','reference',
              'valid_count','changed_query',*rows[0],'plain']
    roster = np.stack([np.broadcast_to(z[k][:,None],(162,34)) if z[k].ndim==1 else z[k]
                       for k in values],-1)
    seal(out,files={'transfer.npz':sha},inputs=digest(data/'done.json'),core=w.PARENT,pins=pins,
         cache=w.scale.CACHE,taps=w.bs.CACHE,parent=PARENT,split=PINS['split'],joint=PINS['joint'],
         moment=w.field.eh.M64,script=digest(Path(__file__)),report=report,columns=values,
         roster=roster[39:].tolist(),outside=outside[39:].tolist(),quiet=quiet.astype(int).tolist(),
         history=np.stack([i,j,a],1).tolist(),length=np.linalg.norm(action[outside].astype(float),axis=2).tolist(),
         scope='Frozen transfer on development groups. No site labels, physical review or decisions.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
