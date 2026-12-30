"""M14a. Frozen readout. OUT MODEL SITE TARGET PREP CLOCK GRID."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.score import check, digest
from . import coupling, plane_score as ps, quantile_draw as draw
from .plane_fit import readout, TRAIN
from .signature_score import evidence, measurements
from .curve_score import component_sums, summarize

MODES = ('median','rank','reverse','independent','old','fresh','low','high','zero')
KEYS = ('brier','miss','active_miss','false_free','false_contact','alt_both','swap_win',
        'swap_both','swap_double','swap_quiet','swap_reversed','physical_hit4',
        'physical_joint4','swap_contrast_joint4','original_swap_both','zero')


def mixing(bits):
    k = bits.shape[-1]
    lower, upper = coupling.bounds(bits)
    mid = bits[:,k//2,k//2]
    rank = np.trace(bits,axis1=1,axis2=2)
    reverse = np.trace(bits[:,:,::-1],axis1=1,axis2=2)
    independent = bits.sum((1,2))
    check(k%2==1 and (rank>=mid).all() and (reverse>=mid).all()
          and (independent>=mid).all(), 'median support lost')
    check((independent>=k*lower).all() and (independent<=k*upper).all() and
          all((lower<=a).all() and (a<=upper).all() for a in (rank,reverse)), 'bounds')
    return dict(median=mid,rank=rank/k,reverse=reverse/k,independent=independent/(k*k),
                old=mid*rank/k,fresh=(~mid)*rank/k,low=lower/k,high=upper/k,
                zero=np.zeros(len(mid)))


def scores(folder, info, key, saved):
    check(digest(folder/key)==info['files'][key],'grid hash')
    with np.load(folder/key) as z:
        idx = z['index']
        k = draw.K
        b = np.unpackbits(z['packed'],axis=1,count=k*k).reshape(-1,k,k).astype(bool)
    original = saved['support']
    check(len(idx)==len(b) and (np.diff(idx)>0).all() and idx.min()>=0 and idx.max()<original.size
          and b.any((1,2)).all(), 'sparse roster')
    identity = torch.from_numpy(saved['source']).sigmoid().numpy()
    h,a,i = np.unravel_index(idx,original.shape)
    check(saved['valid'][h,i].all(), 'invalid location')
    score = identity[h,i]
    # Reuse GPU sigmoid at observed positive locations to preserve exact ties.
    hit = original[h,a,i]
    close = np.isclose(score,hit,rtol=0,atol=1.e-6)
    check(close[hit>0].all(), 'inconsistent identity')
    score = np.where(hit>0,hit,score)
    for name, scale in mixing(b).items():
        support = np.zeros_like(original)
        support[h,a,i] = score*scale
        if name=='median':
            check(np.array_equal(original,support),'M13c peak replay')
        yield name,support


def laws(parent,meta,arm,seed,fold):
    result = []
    for k in range(4):
        tr,te = np.flatnonzero(fold!=k), np.flatnonzero(fold==k)
        ck = draw.pf.sf.witness_edit.checkpoint(parent,meta,f'{arm}_{seed}_{k}',tr,te)
        fn = ck['readout']
        check((fn['weight']>=0).all(), 'monotone law')
        result.append((te,fn))
    return result


def risk(peak, fixed, law):
    out = np.full_like(fixed,np.nan)
    for te,fn in law:
        out[te] = readout(torch.from_numpy(peak[te,...,None]),
                          torch.from_numpy(fixed[te]),fn)['risk'].numpy()
    check(np.isfinite(out).all(),'readout finite')
    return out


def changed(base, current, code):
    a,b = base>=.5,current>=.5
    return {name:dict(up=int((mask&~a&b).sum()),down=int((mask&a&~b).sum()))
            for name,mask in [('active',code==2),('danger',code!=0),('legal',code==0)]}


def main(out,model,site,target,prep,clock,folder):
    pin,meta,panel,pairs = ps.inputs(out,model,site,target,prep,clock)
    receipt = ps.pinned(out,folder)
    info = json.loads((folder/'done.json').read_bytes())
    check(info['architecture']=='QuantileGrid' and info['parent']==pin==draw.PARENT
          and info['arms']==list(TRAIN) and info['k']==draw.K, 'experiment identity')
    methods, switches, limits, denominator = {},{},{},{}
    ledger = {**pairs,**panel}
    code = panel['code']
    for arm in TRAIN:
        records = {m:{} for m in MODES}
        totals = {m:{} for m in MODES}
        for seed in ps.ms.SEEDS:
            ref = laws(model,meta,'geometry',seed,panel['fold'])
            own = laws(model,meta,arm,seed,panel['fold'])
            with draw.check_npz(model,meta,arm,seed) as z:
                saved = {k:z[k] for k in ('fixed','risk','fixed_law_risk','support','source','valid')}
            for m,q in scores(folder,info,f'{arm}_{seed}.npz',saved):
                peak = q.max(-1)
                vals = dict(support=q, peak=peak, own=risk(peak,saved['fixed'],own),
                            shared=risk(peak,saved['fixed'],ref))
                if m in ('rank','median','high','independent','reverse'):
                    true_peak = np.where(panel['local']==1,q,0.).max(-1)
                    vals['witness'] = risk(true_peak,saved['fixed'],own)
                if m=='median':
                    for field,key in [('own','risk'),('shared','fixed_law_risk')]:
                        check(np.allclose(vals[field],saved[key],rtol=0,atol=1e-6)
                              and np.array_equal(vals[field]>=.5,saved[key]>=.5),'calibration replay')
                for field,v in vals.items():
                    if field not in totals[m]:
                        totals[m][field] = np.zeros_like(v,dtype=float)
                    totals[m][field] += v
                records[m][str(seed)] = {k:v for k,v in vals.items() if k!='support'}
        for m in MODES:
            records[m]['mean'] = {k:v/len(ps.ms.SEEDS) for k,v in totals[m].items()}
        methods[arm],switches[arm] = {},{}
        for m in MODES:
            methods[arm][m] = {}
            for seed,record in records[m].items():
                tag = arm+'_'+m+'_'+seed
                ledger.update({tag+'_'+k:v for k,v in record.items() if k!='support'})
                # Per seed the key outcomes are measured directly, no averaging of selections.
                if seed!='mean':
                    y = record['own']
                    h,a,j,b = pairs['swap'].T
                    methods[arm][m][seed] = dict(
                        miss=int(((code>0)&(y<.5)).sum()), legal=int(((code==0)&(y>=.5)).sum()),
                        swap_both=int(((y[h,a]>=.5)&(y[j,b]<.5)).sum()))
                    continue
                fields = evidence(panel,pairs,record['support'])
                ledger.update({tag+'_'+k:v for k,v in fields.items()})
                for name in ('own','shared'):
                    metrics = measurements(panel,pairs,record[name],fields)
                    vals = {key:metrics[key] for key in KEYS}
                    report,counts,_ = summarize(component_sums(vals,panel['component']))
                    check(denominator.setdefault('all',counts)==counts,'metric roster')
                    methods[arm][m][name] = report
                if 'witness' in record:
                    mask = code==2
                    methods[arm][m]['active_witness_miss'] = int((mask&(record['witness']<.5)).sum())
                switches[arm][m] = changed(records['median']['mean']['own'],record['own'],code)
        active = code==2
        missed = active & (records['median']['mean']['own']<.5)
        limits[arm] = {m:dict(among54=int((active&(records[m]['mean'][k]<.5)).sum()),
                             among_missed=int((missed&(records[m]['mean'][k]<.5)).sum()))
                       for m,k in [('high','own'),('rank','own'),('median','own')]}
        for mode in ('rank','reverse','independent'):
            for key in ('own','shared'):
                lo,r,hi = (records[n]['mean'][key] for n in ('low',mode,'high'))
                check((lo<=r+1e-6).all() and (r<=hi+1e-6).all(),'risk bounds')
        print(arm,limits[arm],flush=True)
        del totals, records
    files = {'cases.npz':ps.signature_targets.save(out,'cases.npz',**ledger)}
    ps.seal(out,parent=pin,grid=receipt,methods=methods,switches=switches,limits=limits,
            denominators=denominator,files=files,arms=TRAIN,seeds=ps.ms.SEEDS,
            scope='Frozen M13c F3 development. Low and high relax shared coupling. '
                  'Witness uses certified points only. No action executed. No policy update.')


if __name__ == '__main__':
    torch.set_num_threads(3)
    main(*map(Path,sys.argv[1:]))
