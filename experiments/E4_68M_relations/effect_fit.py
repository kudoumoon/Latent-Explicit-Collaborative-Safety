"""M9b. Same M7 network and readout. Supervise the action effects at each source.

OUT DATA GROUP PREP CAP TARGET OWNERS FIELD GEO REFERENCE CLOCK CACHE
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_68G_relations.surface import view
from . import core_taps, curve_fit as curve, curve_score, wide, witness_fit as fit
from . import material_fit as mat, material_model as mm
from .train import f, truth, setup, inputs, seal, TARGET, OWNERS, FIELD
from .transport_fit import CACHE
from .witness import readout

ARMS = ('effect','geometry','misplaced','broadcast','nochange','peak','terminal','static')
TRACE = ('identity','level','change','winner_active','winner_pred','winner_teacher',
         'unique_winners','source_grad_norm','motion_grad_norm_in_radii')


def moving_gap(point, motion, plane, actions):
    """M7's exact forward, choosing a zero subgradient on exact axis coincidence."""
    trail = torch.cat((point[:,None],point[:,None]-motion.flip(1)),1)
    projected = (trail.flatten(1,2)@plane).reshape_as(trail)
    altitude = trail-projected
    swept = []
    for j,(a,b) in enumerate(zip(mm.TIMES,mm.TIMES[1:])):
        x = projected[:,j,None]-actions[:,:,None]*a
        y = projected[:,j+1,None]-actions[:,:,None]*b
        z = altitude[:,j,None]
        swept.append(mm._closest(x,y-x,z,altitude[:,j+1,None]-z))
    squared = torch.stack(swept).amin(0)
    zero = squared==0.
    return torch.where(zero,0.,torch.where(zero,1.,squared).sqrt())-mm.RADIUS


@torch.no_grad()
def reference(frame, valid, active, offset):
    """Local support for this moving source, not a free-space label."""
    f.check(torch.equal(valid,frame.valid[:,-1]) and not (active & ~valid).any(),
            'activity requires measurement')
    past = torch.where(active[:,None,:,None],offset,0.)
    g = mm.clearance(frame.xyz[:,-1],past,frame.plane,frame.actions)
    return active[:,None]*torch.sigmoid(-g/mm.RADIUS)


def difference(err):
    triples = err.unflatten(0,(-1,3))
    return (triples-triples.roll(1,1)).flatten(0,1)


def objectives(q, target, mode):
    # Error on the downstream maximum cannot exceed the infinity norm of
    # the per-centre errors. The converse is false if the winner changes.
    err = q-target
    if mode=='peak':
        err = q.amax(-1,keepdim=True)-target.amax(-1,keepdim=True)
    level = err.square().amax(-1).mean()
    change = difference(err).square().amax(-1).mean()
    return level,change


def step(model, x, bank, frame, rows, active, target, mode, opt):
    source, motion = mat.forward(model,x,bank,rows)
    source.retain_grad()
    motion.retain_grad()
    valid = frame.valid[:,-1]
    neg = valid & ~active
    f.check(active.any() and neg.any() and torch.equal(active[::3].repeat_interleave(3,0),
                                                       active), 'triple coverage')
    identity = .5*(F.softplus(-source[active]).mean()+F.softplus(source[neg]).mean())
    g = moving_gap(frame.xyz[:,-1],motion,frame.plane,frame.actions)
    q = mm.concern(source,g,valid).exp()
    level,change = objectives(q,target,mode)
    loss = identity+level
    if mode!='nochange':
        loss = loss+change
    fit.update(model,opt,loss)
    with torch.no_grad():
        worst = (q-target).abs().argmax(-1)
        distinct = (worst.sort(-1).values.diff(dim=-1)!=0).sum()+len(q)
        values = (identity,level,change,active.gather(1,worst).float().mean(),
                  (worst==q.argmax(-1)).float().mean(),(worst==target.argmax(-1)).float().mean(),
                  distinct,source.grad.norm(),motion.grad.norm()*mm.RADIUS)
        return torch.stack(values).tolist()


def train(model, x, bank, measured, tr, targets, plan, mode):
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    trace = []
    for ids,_ in plan:
        loc = np.searchsorted(tr,ids)
        f.check(np.array_equal(tr[loc],ids) and not (ids[::3]%3).any() and
                np.array_equal(ids,(ids[::3,None]+np.arange(3)).ravel()),'triples')
        trace.append(step(model,x,bank,measured.subset(ids),ids,*(v[loc] for v in targets),mode,opt))
    f.check(np.isfinite(trace).all(),'training trace')
    return model.eval(),trace


def record(dst, result, te):
    for name, value in result.items():
        f.check(value.dtype==torch.float32 and torch.isfinite(value).all(),'invalid prediction')
        if name not in dst:
            dst[name] = np.full((39,*value.shape[1:]),np.nan,np.float32)
        dst[name][te] = value.numpy()


def main(out,data,group,prep,cap,target,owners,field,geo,reference_run,clock,cache):
    device = setup()
    key = curve.pinned(out,reference_run)
    receipt = json.loads((reference_run/'done.json').read_bytes())
    f.check(key==curve_score.FIXED_FROM and curve.pinned(out,clock)==mat.CLOCK and
            curve.pinned(out,cache)==CACHE,'fixed, clock or cache')
    info = inputs(prep,cap)
    common,graphs,groups,masks,_ = fit.prepare(data,group,prep,field,geo,device)
    code = truth(target,owners)
    with np.load(prep/'public.npz') as src:
        measured = view(src,device)
    targets = []
    for m in masks:
        tr = np.flatnonzero(m['core'])
        valid,active,offset = mat.supervision(clock,measured,tr)
        targets.append((active,reference(measured.subset(tr),valid,active,offset)))
    bank = core_taps.load(cache,device)
    print('loaded native slots',tuple(bank.shape),flush=True)
    files,curves = {}, {}
    for seed in f.SEEDS:
        fixed = curve.anchor(reference_run,receipt,seed)
        for arm in ARMS[:-1]:
            seen = np.zeros(39,int)
            records = {}
            for k,m in enumerate(masks):
                tr,te = (np.flatnonzero(m[q]) for q in ('core','test_core'))
                plan = wide.schedule(groups,m,seed,k)['core']
                x = (common[0],*graphs[k])
                net_arm = 'material' if arm in ('effect','peak','nochange') else arm
                torch.manual_seed(seed)
                net,trace = train(mm.Material(net_arm).to(device),x,bank,measured,tr,targets[k],plan,arm)
                a,z = (mat.predict(net,x,bank,ids,measured) for ids in (tr,te))
                law,values = mat.infer(a,z,'moving',code[tr],fixed[te])
                laws = {arm:law}
                record(records.setdefault(arm,{}),values,te)
                if arm=='effect':
                    laws['static'],base = mat.infer(a,z,'static',code[tr],fixed[te])
                    base['fixed_law_risk'] = readout(mat.scores(z,'static')[...,None],fixed[te],law)['risk']
                    record(records.setdefault('static',{}),base,te)
                tag = f'{arm}_{seed}_{k}'
                fit.nested.save(out,tag+'.pt',net,trace,tr,files,arm=arm,seed=seed,
                                fold=k,test=te.tolist(),readout=laws,net_arm=net_arm)
                curves[tag] = dict(train=trace,rates={n:v['weight'].tolist() for n,v in laws.items()})
                seen[te] += 1
                del net,a,z,values
                print(tag,trace[-1],flush=True)
            f.check((seen==1).all(),'OOF roster')
            for name,values in records.items():
                f.write(out,f'{name}_{seed}',values,files)
    with (out/'training.json').open('x') as stream:
        json.dump(curves,stream,allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    seal(out,architecture='Effect',files=files,public=info['public'],group=wide.GROUP,
         dataset=wide.DATA,owners=OWNERS,target=TARGET,arms=ARMS,seeds=f.SEEDS,
         steps=wide.STEPS,fixed_from=key,capture=f.sha(cap/'done.json'),field=FIELD,
         geo=fit.GEO,cache=CACHE,clock=mat.CLOCK,trace_fields=TRACE,
         peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
