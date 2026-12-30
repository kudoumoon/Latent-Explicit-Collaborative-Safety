"""M8b. Fit paths and compare integrating physically distinct sweeps with averaging points.

OUT DATA GROUP PREP CAP TARGET OWNERS REFERENCE CLOCK CACHE
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68G_relations.surface import view
from . import core_taps, curve_fit as curve, curve_score, material_fit as mat
from . import transport_basis as tb, wide, witness_fit as fit
from .train import f, truth, setup, inputs, seal, TARGET, OWNERS
from .witness import readout

CACHE = '3ce25c98c4c05bcaa8229feeeeee0cbc105e2c0033b57def4b5095c6cdb3ce4d'


def train(net, b, tokens, tr, targets, plan):
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for rows, _ in plan:
        loc = np.searchsorted(tr, rows)
        f.check(np.array_equal(tr[loc],rows) and not (rows[::3]%3).any()
                and np.array_equal(rows,(rows[::3,None]+np.arange(3)).ravel()), 'triples')
        sub = b.batch(rows)
        logits, weights = net(None if net.arm=='geometry' else tokens[rows], sub)
        parts, count = tb.loss(logits, weights, sub, *(v[loc] for v in targets))
        fit.update(net,opt,parts[:2].sum() if net.arm=='noaction' else parts.sum())
        trace.append([*parts.detach().tolist(),int(count)])
        del parts, logits, weights
    f.check(np.isfinite(trace).all(), 'trace')
    return net.eval(), trace


@torch.no_grad()
def predict(net, b, tokens, ids):
    results = {}
    for start in range(0,len(ids),6):
        rows = ids[start:start+6]
        sub = b.batch(rows)
        h = None if net.arm == 'geometry' else tokens[rows]
        source, weights = net(h,sub)
        methods = {net.arm: weights}
        if net.arm=='transport':
            static = torch.full_like(weights,-torch.inf)
            static[...,0] = 0.
            methods.update(uniform=tb.normalize(torch.zeros_like(weights),sub),
                           static=static, redirect=net(h,sub,redirect=True)[1])
        for name, w in methods.items():
            row = tb.outputs(source,w,sub)
            for key in (('moving','collapsed') if name=='transport' else ('moving',)):
                field = key if key=='collapsed' else name
                values = dict(source=source, motion=row['motion'], support=row[key], weights=row['weights'])
                results.setdefault(field,[]).append({k:v.cpu() for k,v in values.items()})
        del h
    return {key: {k:torch.cat([row[k] for row in rows]) for k in rows[0]}
            for key,rows in results.items()}


def infer(train_pred, test_pred, labels, fixed):
    laws, predictions = {}, {}
    for name, row in test_pred.items():
        gap = -tb.RADIUS*train_pred[name]['support'].amax(-1)
        law = curve.calibrate(gap,labels)
        score = row['support'].amax(-1)[...,None]
        values = readout(score,fixed,law)
        frozen = readout(score,fixed,laws['transport'])['risk'] if 'transport' in laws else values['risk']
        predictions[name] = dict(**row,**values,fixed=fixed,fixed_law_risk=frozen)
        laws[name] = law
    return laws,predictions


def main(out, data, group, prep, cap, target, owners, reference, clock, cache):
    device = setup()
    key = curve.pinned(out,reference)
    receipt = json.loads((reference/'done.json').read_bytes())
    f.check(key == curve_score.FIXED_FROM and curve.pinned(out,clock)==mat.CLOCK
            and curve.pinned(out,cache)==CACHE, 'fixed, clock or cache')
    info = inputs(prep,cap)
    public, groups, masks, _ = wide.read(data,group)
    code = truth(target,owners)
    with np.load(prep/'public.npz') as src:
        f.check(np.array_equal(src['action'],public['action'][:39]), 'alignment')
        measured = view(src,device)
        b = tb.build(src,device)
    f.check(torch.equal(b.valid,measured.valid[:,-1])
            and torch.allclose(b.xyz,measured.xyz[:,-1].to(b.xyz),atol=1.e-6,rtol=1.e-6),
            'physical centres')
    targets = []
    for mask in masks:
        tr = np.flatnonzero(mask['core'])
        valid, active, offset = mat.supervision(clock,measured,tr)
        f.check(torch.equal(valid,b.valid[tr]),'teacher validity')
        targets.append((active,offset,tb.label_motion(b.batch(tr),active,offset)))
    tokens = core_taps.load(cache,device)
    print('loaded native slots',tuple(tokens.shape),flush=True)
    files, curves = {}, {}
    for seed in f.SEEDS:
        fixed = curve.anchor(reference,receipt,seed)
        for arm in tb.TRAINED:
            seen = np.zeros(39,int)
            records = {}
            for k, mask in enumerate(masks):
                tr, te = (np.flatnonzero(mask[q]) for q in ('core','test_core'))
                plan = wide.schedule(groups,mask,seed,k)['core']
                torch.manual_seed(seed)
                net, trace = train(tb.Transport(arm).to(device),b,tokens,tr,targets[k],plan)
                a = predict(net,b,tokens,tr)
                z = predict(net,b,tokens,te)
                laws, predictions = infer(a,z,code[tr],fixed[te])
                for name, values in predictions.items():
                    dst = records.setdefault(name,{})
                    for field, value in values.items():
                        f.check(value.dtype == torch.float32 and torch.isfinite(value).all(),
                                'invalid prediction')
                        if field not in dst:
                            dst[field] = np.full((39,*value.shape[1:]),np.nan,np.float32)
                        dst[field][te] = value.numpy()
                tag = f'{arm}_{seed}_{k}'
                fit.nested.save(out,tag+'.pt',net,trace,tr,files,arm=arm,seed=seed,
                                fold=k,test=te.tolist(),readout=laws)
                curves[tag] = dict(train=trace,rates={n:v['weight'].tolist() for n,v in laws.items()})
                seen[te] += 1
                del net,a,z,predictions
                print(tag,trace[-1],flush=True)
            f.check((seen==1).all(),'OOF coverage')
            for name, values in records.items():
                f.write(out,f'{name}_{seed}',values,files)
    with (out/'training.json').open('x') as stream:
        json.dump(curves,stream,allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    seal(out,architecture='Transport',files=files,public=info['public'],group=wide.GROUP,
         dataset=wide.DATA,owners=OWNERS,target=TARGET,arms=tb.ARMS,seeds=f.SEEDS,
         steps=wide.STEPS,fixed_from=key,capture=f.sha(cap/'done.json'),cache=CACHE,
         paths=tb.PATHS,clock=mat.CLOCK,peak=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
