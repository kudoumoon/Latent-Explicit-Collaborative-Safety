"""M14b. OUT DATA GROUP PREP TARGET OWNERS GRID PARENT IDENTITY LABELS."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from . import quantile_draw as draw, witness_pool as pool, wide, ray_motion, witness_score
from . import signature_fit as sf
from .train import f, setup, truth, seal, TARGET, OWNERS

GRID = '5f9b4e92d93bf692ddbea100776c0587048b619b45745ecf7073c1421bf87677'


def grid_rows(z,k,tr,te,dev):
    """Each fold gets its OWN in-sample histories. Only test uses OOF grid."""
    f.check(np.array_equal(z[f'rows{k}'],tr) and
            np.array_equal(np.sort(np.r_[tr,te]),np.arange(39)),'phase alignment')
    q = np.empty_like(z['q'])
    q[tr] = z[f'train{k}']
    q[te] = z['q'][te]
    f.check(np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all(),'quantiles')
    return torch.as_tensor(q,device=dev)


def expected(z):
    idx = z['index']
    bit = np.unpackbits(z['packed'],axis=1,count=81).reshape(-1,9,9)
    out = np.zeros((39*34*1560,9),bool)
    out[idx] = bit.diagonal(axis1=1,axis2=2)
    return out.reshape(39,34,1560,9)


def predict(source, pool_net, gap, valid, te, tr, code, fixed, records, rates):
    laws = {}
    for a,sub in enumerate((tr,te)):
        sites = pool.represent(gap[sub],source[sub],valid[sub])
        forecasts = pool.infer(sites,pool_net)
        for name,value in forecasts.items():
            if a==0:
                top = value.amax(-1)
                laws[name] = sf.curve.calibrate(-sf.tb.RADIUS*top,code[tr])
                continue
            law = laws[name]
            support = value.cpu()
            peak = support.amax(-1)[...,None]
            result = sf.readout(peak,fixed[te],law)
            records[name]['risk'][te] = result['risk'].numpy()
            records[name]['support'][te] = support.numpy()
            for key in ('weight','bias'):
                records[name][key][te] = float(law[key].flatten()[0])
            rates[name] = [float(law['weight'][0,0]),float(law['bias'][0])]
    return laws


def main(out,data,group,prep,target,owners,grid,parent,identity,labels):
    dev = setup()
    for path,sha in [(grid,GRID),(parent,draw.PARENT),(identity,sf.PARENT),(labels,sf.LABELS)]:
        f.check(sf.curve.pinned(out,path)==sha,'inputs')
    meta,previous,old,lab = [json.loads((path/'done.json').read_bytes())
                            for path in (grid,parent,identity,labels)]
    f.check(f.sha(prep/'public.npz')==witness_score.PUBLIC and
            meta['parent']==draw.PARENT and meta['k']==9 and previous['parent']==sf.PARENT
            and lab['site']==sf.probe_edit.SITE,'editions')
    public,_,masks,_ = wide.read(data,group)
    code = truth(target,owners)
    with np.load(prep/'public.npz') as src:
        f.check(np.array_equal(src['action'],public['action'][:39]),'action roster')
        bank = sf.tb.build(src,dev)
        v = ray_motion.estimate(src)
    normal = torch.as_tensor(v.normal,device=dev,dtype=torch.float32)
    base = torch.as_tensor(v.motion['normal'],device=dev,dtype=torch.float32)
    valid = torch.as_tensor(v.mask['normal'],device=dev)
    files,summary = {},{}
    for seed in f.SEEDS:
        for arm in draw.pf.TRAIN:
            key = f'{arm}_{seed}.npz'
            f.check(f.sha(grid/key)==meta['files'][key],'grid file')
            with draw.check_npz(parent,previous,arm,seed) as z:
                fixed = torch.from_numpy(z['fixed'])
                original = z['support']
                frozen = z['source']
                old_risk = z['risk']
            records = {name:dict(risk=np.full_like(old_risk,np.nan),
                                  support=np.full_like(original,np.nan),
                                  fixed=fixed.numpy(),source=frozen,
                                  weight=np.full(39,np.nan),bias=np.full(39,np.nan))
                       for name in pool.MODES}
            seen = np.zeros(39,int)
            with np.load(grid/key) as z:
                reference = expected(z)
                for k,mask in enumerate(masks):
                    tr,te = (np.flatnonzero(mask[a]) for a in ('core','test_core'))
                    q = grid_rows(z,k,tr,te,dev)
                    geo = sf.recover(identity,old,seed,k,'geometry',tr,te,dev)
                    with torch.no_grad():
                        source = torch.cat([geo(None,bank.batch(slice(i,i+6)))[0]
                                            for i in range(0,39,6)])
                        gap = pool.diagonal(bank,normal,base,q)
                    f.check(np.array_equal(source[te].cpu().numpy(),frozen[te]),'identity replay')
                    bits = (gap[te]<-.001)&valid[te,None,:,None]
                    f.check(np.array_equal(bits.cpu().numpy(),reference[te]),'sweep replay')
                    name = f'train_{k}.npz'
                    f.check(f.sha(labels/name)==lab['files'][name],'fold labels')
                    with np.load(labels/name) as train:
                        f.check(np.array_equal(train['rows'],tr),'physical supervision fold')
                        member = torch.as_tensor(train['active'],device=dev)
                        label = torch.as_tensor(train['labels'],device=dev)
                    y = torch.as_tensor(code[tr]>=2,device=dev)
                    sites = pool.represent(gap[tr],source[tr],valid[tr])
                    model,trace,counts = pool.learn(sites,member,label,y)
                    rates = {}
                    laws = predict(source,model,gap,valid,te,tr,code,fixed,records,rates)
                    tag = f'{arm}_{seed}_{k}'
                    sf.fit.nested.save(out,tag+'.pt',model,trace,tr,files,
                                       arm=arm,seed=seed,fold=k,test=te.tolist(),laws=laws)
                    summary[tag] = dict(counts=counts,rates=rates,final=trace[-1],
                                        weights=(model.weight*model.mask).cpu().tolist(),
                                        bias=model.bias.cpu().tolist())
                    print(tag,counts,flush=True)
                    seen[te] += 1
            f.check((seen==1).all() and np.array_equal(records['median']['support'],original),
                    'M13c support mismatch')
            replay = records['median']['risk']
            f.check(np.allclose(replay,old_risk,atol=1e-6,rtol=0) and
                    np.array_equal(replay>=.5,old_risk>=.5),'M13c calibration mismatch')
            for mode,row in records.items():
                name = f'{arm}_{mode}_{seed}.npz'
                f.check(all(np.isfinite(x).all() for x in row.values()),'complete table')
                with (out/name).open('xb') as stream:
                    np.savez_compressed(stream,**row)
                files[name] = f.sha(out/name)
            del records
    with (out/'training.json').open('x') as fp:
        json.dump(summary,fp,allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    seal(out,architecture='WitnessPool',arms=draw.pf.TRAIN,modes=pool.MODES,seeds=f.SEEDS,
         parent=draw.PARENT,grid=GRID,identity=sf.PARENT,labels=sf.LABELS,files=files,
         steps=pool.STEPS,target=TARGET,owners=OWNERS,group=wide.GROUP,data=wide.DATA,
         peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
         counts={k:v['counts'] for k,v in summary.items()})


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
