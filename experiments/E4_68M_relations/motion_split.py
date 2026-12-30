"""M13b. Privileged tests only. OUT PREP SITE CLOCK LINK."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68G_relations.align import window
from . import patch_scope as ps, wide, ray_motion as ray
from . import signature_targets as targets, probe_edit, witness_score
from .curve_fit import pinned


def split(d, plane, normal):
    normal_motion = ray.project(d,normal)
    horizontal = np.einsum('btsj,bji->btsi',d,plane)
    return normal_motion, horizontal-normal_motion, d-horizontal


def restore(base, correction, use):
    check(use.shape == base.shape[:-1] and use.dtype == bool and base.shape == correction.shape,
          'intervention dimensions')
    return np.where(use[...,None],base+correction,base)


def samples(src, active, answer, past):
    addr = window('cpu')[0].numpy()
    rows, sites = np.where(active)
    check((answer[~active] < 0).all(), 'G4 source')
    z = src['z'][:,ray.TIMES].reshape(len(active),3,-1).astype(float)
    y,x = np.divmod(np.arange(active.shape[1]),52)
    rays = np.stack([12*x+6,12*y+6,np.ones_like(x)],-1) @ np.linalg.inv(src['k']).transpose(0,2,1)
    observed = z[...,None]*rays[:,None]
    target = answer[rows,sites]
    verified = target>=0
    near = verified & (addr[sites]==target[:,None]).any(1)
    covered = near & (z[rows,1,target.clip(min=0)]>0.)
    exact = np.zeros_like(z,dtype=bool)
    exact[rows,1,sites] = covered
    snap = np.zeros_like(past)
    snap[rows,1,sites] = observed[rows,1,target.clip(min=0)]
    ids = addr[sites]
    xyz = observed[rows[:,None,None],np.arange(3)[None,:,None],ids.clip(min=0)[:,None]]
    ok = (ids[:,None]>=0) & (xyz[...,2]>0.)
    delta = np.linalg.norm(xyz-past[rows,:,sites][:,:,None],axis=-1)
    column = np.where(ok,delta,np.inf).argmin(-1)
    best = np.take_along_axis(xyz,column[...,None,None],axis=2)[:,:,0]
    available = np.zeros_like(exact)
    available[rows,:,sites] = ok.any(-1)
    nearest = np.zeros_like(snap)
    nearest[rows,:,sites] = best
    diff = np.linalg.norm(snap-past,axis=-1)[exact]
    nn = np.linalg.norm(nearest-past,axis=-1)[available]
    check(diff.size>0 and nn.size>0, 'empty quantization audit')
    return dict(verified=int(verified.sum()), in_window=int(near.sum()), measured=int(covered.sum()),
                moved=int((covered & (target!=sites)).sum()), same=int((covered & (target==sites)).sum()),
                measured_mae=float(diff.mean()), measured_over_1cm=int((diff>.01).sum()),
                measured_over_10cm=int((diff>.1).sum()), nearest_mae=float(nn.mean()),
                nearest_count=int(nn.size)), exact, snap, available, nearest


def variations(v, active, past, exact, snap, available, nearest):
    check((v.mask['normal'] | ~active).all(), 'normal reference unavailable on active surface')
    base = v.motion['normal']
    current = v.point[:,None]
    known = np.broadcast_to(active[:,None], base.shape[:-1])
    use = dict(all=known, both=known & (np.arange(3)!=2)[None,:,None],
               middle=known & (np.arange(3)==1)[None,:,None])
    yield 'static',np.zeros_like(base)
    yield 'ray',v.motion['ray']
    yield 'normal',base
    for label,points,valid,scope in [('truth',past,known,use), ('verified_true',past,exact,{'middle':use['middle']}),
                                    ('verified_snap',snap,exact,{'middle':use['middle']}),
                                    ('nearest',nearest,available,use)]:
        residual = points-current-base
        n,t,h = split(residual,v.plane,v.normal)
        parts = dict(normal=n,tangent=t,plane=n+t,full=residual)
        if label=='truth':
            parts['height'] = h
        for group,mask in scope.items():
            for kind,delta in parts.items():
                yield '_'.join((label,group,kind)),restore(base,delta,valid & mask)


def main(out,prep,site,clock,link):
    check(pinned(out,site)==probe_edit.SITE and pinned(out,clock)==ps.rs.CLOCK
          and digest(prep/'public.npz')==witness_score.PUBLIC and digest(link)==wide.nested.LINK,
          'sealed sources')
    for path, name in [(site,'sites.npz'), (clock,'material.npz')]:
        check(digest(path/name)==json.loads((path/'done.json').read_bytes())['files'][name], 'source')
    with np.load(site/'sites.npz') as z:
        panel = {k:z[k] for k in ('component','fold','code','swap','contact')}
        active = z['masks_active']
        label = targets.target(active,z['lower_m'],z['upper_m'])
    with np.load(clock/'material.npz') as z:
        check(np.array_equal(z['mask'],active),'material alignment')
        past = z['past']
    with np.load(link) as z:
        answer = z['labels'][:,4]
    with np.load(prep/'public.npz') as src:
        v = ray.estimate(src)
        coverage, exact, snap, available, nearest = samples(src,active,answer,past)
        bank = ps.tb.build(src,'cpu')
    sample = bank.gap.numpy().transpose(0,2,1,3)[active]<-.001
    p = ps.jl.panel(sample,label.transpose(0,2,1)[active],bank.available.numpy()[active])
    check(len(p.i)==116772 and (ps.jl.scopes(p)['different'] & p.unreachable).sum()==2393,
          'original pairs')
    comp = panel['component'][np.where(active)[0]]
    code = panel['code']
    groups = dict(active=code==2,dual=code==3,fixed=code==1,free=(code==0)&~panel['contact'],
                  contact=panel['contact'])
    methods,ledger,outputs = {},dict(**panel,active=active,exact=exact,available=available),{}
    for key,disp in variations(v,active,past,exact,snap,available,nearest):
        gap = ps.rs.predictions(v._replace(motion={'edit':disp}), 'edit')
        check(np.isfinite(gap).all(), 'sweep gaps')
        b = gap.transpose(0,2,1)[active]<-.001
        result, outcome = ps.single(b[...,None],np.zeros(len(comp),int),panel,active,label,p,comp,groups)
        err = np.linalg.norm(v.point[:,None]+disp-past,axis=-1)
        result['mae'] = [float(q[active].mean()) for q in err.transpose(1,0,2)]
        methods[key], outputs[key] = result, outcome
        ledger[key+'_bits'] = b
        ledger.update({key+'_'+k:x for k,x in outcome.items()})
    for key in methods:
        methods[key]['change'] = ps.changes(outputs[key], outputs['normal'],p,groups)
    check(methods['normal']['joint_positive']==1061 and
          methods['truth_all_full']['active_only_oracle']['swap']==88, 'reference methods')
    files = {'cases.npz':targets.save(out,'cases.npz',**ledger)}
    seal(out,site=probe_edit.SITE,clock=ps.rs.CLOCK,public=witness_score.PUBLIC,link=wide.nested.LINK,
         coverage=coverage,methods=methods,files=files,script=digest(Path(__file__)),
         scope='Privileged F3 active-only analysis. Reference normal elsewhere. Window radius 7. '
               'Measured grid centre may be a different surface. Nearest uses true positions. '
               'No deployment or real decision claim. Rows restricted to active source before scoring.')


if __name__ == '__main__':
    torch.set_num_threads(3)
    main(*map(Path,sys.argv[1:]))
