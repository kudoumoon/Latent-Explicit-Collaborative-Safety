"""M13a. Can local rigid flow restore paired evidence? OUT PREP SITE CLOCK."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import joint_local as jl, patch_motion as pm, probe_edit, ray_motion as ray
from . import ray_score as rs, signature_targets as targets, transport_basis as tb
from . import witness_score
from .curve_fit import pinned

PATHS = (*tb.PATHS, 'centre', 'midpoint', 'translation', 'rigid', 'swap_t', 'swap_r')
BASE = tuple(range(5))
ARMS = dict(base=BASE, cheap=BASE+(5,6), patch=BASE+(7,8), shuffled=BASE+(9,10),
            plus_translation=BASE+(7,), plus_rigid=BASE+(8,), complete=BASE+(5,6,7,8))


def permutation(mask):
    """Cyclically exchange the whole two-path bundle within joint-availability strata."""
    n, s, k = mask.shape
    code = mask.astype(int) @ (1 << np.arange(k))
    seq = np.broadcast_to(np.arange(s), (n,s)).copy()
    for i, values in enumerate(code):
        for category in np.unique(values):
            loc = np.flatnonzero(values == category)
            seq[i,loc] = np.roll(loc,len(loc)//2)
    check(np.array_equal(mask[np.arange(n)[:,None],seq],mask), 'permutation mask')
    return seq


def pick(err, mask):
    check(err.shape == mask.shape and (err[mask] >= 0).all(), 'candidate errors')
    scores = np.where(mask,err,np.inf)
    return np.where(np.isfinite(scores).any(-1), scores.argmin(-1), -1)


def validation(v, k, depth, motion):
    """Predict two intermediate observations, unused in all motion fits."""
    result = np.zeros_like(v.valid, float)
    for j,t in enumerate((30,39)):
        mid = v.point + .5*(motion[:,j]+motion[:,j+1])
        _, known, _, err = tb.queries(mid[:,:,None],k,depth[:,t])
        result += np.where(known[...,0],np.abs(err[...,0]),np.inf)
    return result


def proposals(src):
    v = ray.estimate(src)
    a = pm.estimate(src,v)
    mid = .5*(v.motion['normal']+v.motion['ray'])
    centre, centre_mask = pm.centre(v)
    extra = dict(centre=centre,midpoint=mid,**a.motion)
    masks = dict(centre=centre_mask,midpoint=v.mask['normal'],**a.mask)
    n = len(v.valid)
    perm = permutation(np.stack([a.mask[k] for k in pm.METHODS],-1))
    for name, new in zip(pm.METHODS, ('swap_t','swap_r'), strict=True):
        extra[new] = np.take_along_axis(extra[name],perm[:,None,:,None],axis=2)
        masks[new] = masks[name]
    motion = dict(static=np.zeros_like(centre),**v.motion,**extra)
    mask = dict(static=v.valid,**v.mask,**masks)
    view = v._replace(motion=motion, mask=mask)
    depth, k = src['z'].reshape(n,49,-1).astype(float), src['k'].astype(float)
    check(all(np.isfinite(motion[m][mask[m][:,None].repeat(3,axis=1)]).all()
              for m in PATHS), 'invalid motion')
    costs = np.stack([validation(v,k,depth,motion[m]) for m in PATHS],-1)
    available = np.stack([mask[m] for m in PATHS],-1)
    gap = np.stack([rs.predictions(view,m) for m in PATHS],-1)
    check(np.isfinite(gap).all(), 'sweep')
    return view,a,perm,costs,available,gap


def rosters(available):
    choices = {}
    for arm, ids in ARMS.items():
        selected = np.zeros_like(available)
        selected[...,list(ids)] = available[...,list(ids)]
        choices[arm] = selected
    common = available[...,5:7] & available[...,7:9]
    for arm,start in [('cheap_equal',5),('patch_equal',7)]:
        selected = choices['base'].copy()
        selected[...,start:start+2] = common
        choices[arm] = selected
    return choices


def paired_ok(bits, available, p):
    first = bits[p.i,p.a]
    second = bits[p.i,p.b]
    state = 2*first.astype(np.int8)+second
    return ((state == p.truth[:,None]) & available[p.i]).any(1)


def counts(mask, ids, size=11):
    return np.bincount(ids[mask],minlength=size).tolist()


def relation(bits, available, p, component):
    """All group matching uses only known bits. Candidate masks are applied even if empty."""
    known = p.label >= 0
    usable = available.any(-1)
    match = (bits == p.label[...,None]) & available[:,None]
    feasible = (available & (match | ~known[...,None]).all(1)).any(-1)
    answer = paired_ok(bits,available,p)
    diff = (p.truth==1)|(p.truth==2)
    fixed = p.unreachable & diff
    check(np.all(answer | ~feasible[p.i]), 'whole-centre and pair')
    correct = match.any(-1)
    return dict(available=int(usable.sum()), paths=int(available.sum()),
                joint=int(feasible.sum()), joint_positive=int((feasible & (p.label==1).any(1)).sum()),
                pair_hits=int((diff & answer).sum()), repair=int((fixed & answer).sum()),
                repair_centres=len(np.unique(p.i[fixed & answer])),
                repair_by_component=counts(fixed & answer,component[p.i]),
                repair_two=int((fixed & answer & (p.states==2)).sum()),
                repair_three=int((fixed & answer & (p.states==3)).sum()),
                unresolved_pairs=int((diff & ~usable[p.i]).sum()),
                miss=int(((p.label==1) & ~correct & usable[:,None]).sum()),
                false=int(((p.label==0) & ~correct & usable[:,None]).sum()),
                missing_positive=int(((p.label==1) & ~usable[:,None]).sum()),
                missing_negative=int(((p.label==0) & ~usable[:,None]).sum())), feasible, answer


def swaps(active, labels, swap, feasible):
    h,a,j,b = swap.T
    both = np.zeros_like(active)
    both[active] = feasible
    return ((labels[h,a]==1) & (labels[j,b]==0) & both[h] & both[j]).any(-1)


def single(bits, assigned, panel, active, label, p, comp, groups):
    ind = np.eye(bits.shape[-1],dtype=bool)[assigned.clip(min=0)] & (assigned>=0)[...,None]
    metrics, feasible, ok = relation(bits,ind,p,comp)
    result = swaps(active,label,panel['swap'],feasible)
    metrics['swap_joint'] = int(result.sum())
    h,a,j,b = panel['swap'].T
    ix = np.where(active)[0]
    hit, covered = (bits & ind[:,None]).any(-1), assigned >= 0
    alarm = np.zeros_like(panel['code'],bool)
    np.logical_or.at(alarm,ix,hit)
    full = np.ones(len(active),bool)
    np.logical_and.at(full,ix,covered)
    paired = alarm[h,a] & ~alarm[j,b] & full[h] & full[j]
    metrics['active_only_oracle'] = dict(
        complete_histories=int(full.sum()), swap=int(paired.sum()),
        valid_swaps=int((full[h] & full[j]).sum()),
        **{key:dict(n=int(sel.sum()), complete=int((sel & full[:,None]).sum()),
                    alarm=int((sel & alarm & full[:,None]).sum())) for key,sel in groups.items()})
    return metrics,dict(pair=ok, joint=feasible, alarm=alarm, full=full, swaps=paired)


def changes(result, base, p, groups):
    keep = result['full'] & base['full']
    def transitions(x, y, where):
        return dict(n=int(where.sum()), added=int((x & ~y & where).sum()),
                    removed=int((~x & y & where).sum()))
    return dict(local=transitions(result['pair'],base['pair'],(p.truth==1)|(p.truth==2)),
                **{k:transitions(result['alarm'],base['alarm'],v & keep[:,None])
                   for k,v in groups.items()})


def main(out,prep,site,clock):
    check(pinned(out,site)==probe_edit.SITE and pinned(out,clock)==rs.CLOCK
          and digest(prep/'public.npz')==witness_score.PUBLIC, 'upstream receipts')
    with np.load(prep/'public.npz') as src:
        v,fit,perm,costs,available,gap = proposals(src)
    choices = rosters(available)
    selected = {k:pick(costs,valid) for k,valid in choices.items()}
    for k in range(9):
        selected[PATHS[k]] = np.where(available[...,k],k,-1)
    for folder,name in [(site,'sites.npz'),(clock,'material.npz')]:
        meta = json.loads((folder/'done.json').read_bytes())
        check(digest(folder/name)==meta['files'][name], 'physical input')
    with np.load(site/'sites.npz') as z:
        active = z['masks_active']
        label = targets.target(active,z['lower_m'],z['upper_m'])
        panel = {k:z[k] for k in ('component','fold','code','swap','contact')}
    with np.load(clock/'material.npz') as z:
        check(np.array_equal(active,z['mask']),'material registration')
        past = z['past']
    bits = gap.transpose(0,2,1,3)[active] < -.001
    avail = available[active]
    comp = panel['component'][np.where(active)[0]]
    p = jl.panel(bits[...,:5], label.transpose(0,2,1)[active],avail[:,:5])
    known = p.label>=0
    check(len(p.i)==116772 and int(jl.scopes(p)['different'].sum())==13524
          and int((jl.scopes(p)['different'] & p.unreachable).sum())==2393,'M12 roster')
    code = panel['code']
    groups = dict(active=code==2,dual=code==3,fixed=code==1,
                  free=(code==0)&~panel['contact'],contact=panel['contact'])
    results, ledger = {}, dict(**panel,active=active, perm=perm, cost=costs, available=available,
                               bits=bits,labels=p.label, pairs=np.stack([p.i,p.a,p.b],1))
    for key,eligible in choices.items():
        eligible = eligible[active]
        info, feasible, restored = relation(bits,eligible,p,comp)
        info['swap_joint'] = int(swaps(active,label,panel['swap'],feasible).sum())
        distinct = np.zeros_like(eligible)
        for t in range(bits.shape[-1]):
            duplicate = (((bits[...,:t] == bits[...,t:t+1]) | ~known[...,None]).all(1)
                         & eligible[:,:t]).any(-1)
            distinct[:,t] = eligible[:,t] & ~duplicate
        info['distinct'] = int(distinct.sum())
        results[key] = info
        ledger[key+'_feasible'] = feasible
        ledger[key+'_reachable'] = restored
    check([results['base'][k] for k in ('joint','joint_positive','swap_joint','miss','false')]
          == [3736,1131,66,54,135], 'prior coverage')
    held, diagnostics = {}, {}
    errors = np.stack([np.linalg.norm(v.point[:,None]+v.motion[m]-past,axis=-1).mean(1)
                       for m in PATHS],-1)[active]
    for name,ix in selected.items():
        choice = ix[active]
        row, outputs = single(bits,choice,panel,active,label,p,comp,groups)
        valid = choice>=0
        row['motion_mae_m'] = (float(errors[valid,choice[valid]].mean()) if valid.any() else None)
        row['choice_count'] = np.bincount(choice[valid],minlength=len(PATHS)).tolist()
        if name=='base':
            baseline = outputs
        row['delta_vs_base'] = changes(outputs,baseline,p,groups)
        held[name] = row
        ledger[name+'_choice'] = ix
        ledger.update({name+'_'+key:value for key,value in outputs.items()})
    for key in pm.METHODS:
        ranks = fit.rank[key][active]
        mask = fit.mask[key][active]
        diagnostics[key] = dict(used=int(mask.sum()), ranks=np.bincount(ranks[mask]).tolist(),
                                support=np.bincount(fit.count[key][active]).tolist())
        for attr in ('count','rank','motion'):
            ledger[key+'_'+attr] = getattr(fit,attr)[key]
    files = {'cases.npz':targets.save(out,'cases.npz',**ledger)}
    seal(out,site=probe_edit.SITE,clock=rs.CLOCK,public=witness_score.PUBLIC,files=files,
         paths=PATHS, opportunity=results, selected=held, diagnostics=diagnostics,
         components=np.unique(comp).tolist(), scripts={Path(m).name:digest(Path(m))
         for m in (pm.__file__, __file__,rs.__file__)},
         scope='F3 development only. Held selection sees frames 30 and 39. Raw individual methods '
               'use their own availability. Only teacher-active centres enter the alarm audit. '
               'An active surface alarm is not an overall decision. Roster fixed at M12.')
    print({k:(r['repair'],r['joint'],r['swap_joint']) for k,r in results.items()},flush=True)


if __name__ == '__main__':
    torch.set_num_threads(3)
    main(*map(Path,sys.argv[1:]))
