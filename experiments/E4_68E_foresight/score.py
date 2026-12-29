"""E1. Evaluate sealed joint probabilities, requests and within-family shared credits."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_68A_relation import contrast
from experiments.E4_68B_value import memory
from . import learn as e
from .learn import a, b, d, require, digest, dump

CAPS = (1, 2, 4, 8, 12)


def load(pairs):
    models, pins = {}, {}
    for f, pin in zip(pairs[::2], pairs[1::2], strict=True):
        path = Path(f)
        rec = b.replay.m.check(path, pin)
        native = rec['script']==digest(e.__file__)
        require((native or rec['script'] in (digest(d.__file__), digest(d.c.__file__))) and
                rec['seg']==a.SEG and rec['cache']==a.s.CACHE and rec['epochs']==24 and
                rec['labels']==b.replay.m.PIN and rec['seed'] in a.SEEDS and
                digest(path/'fits.json')==rec['fits'], 'registration')
        fits = json.loads((path/'fits.json').read_bytes())
        for mode in rec['arms']:
            if not native and mode not in ('clearance','relation','delta_old'):
                continue
            file = path/(mode+'.npz')
            name = mode+str(rec['seed'])
            require(digest(file)==rec['files'][file.name] and name not in pins, 'sealed')
            for j in range(6):
                trace = fits[mode+str(j)]
                require(trace['held']==list(range(28*j,28*j+28)) and
                        len(trace['losses'])==24 and np.isfinite(trace['losses']).all(), 'split')
            with np.load(file, allow_pickle=False) as x:
                if native:
                    row = dict(x)
                else:
                    source = x['neutral_source'][:,:,0]
                    row = dict(site=np.logaddexp.accumulate(source,axis=1),
                               peak=expit(np.maximum.accumulate(source,axis=1)),
                               conditional=expit(x['neutral_q'][:,:,0]),
                               risk=expit(np.logaddexp.accumulate(x['neutral_event'][:,:,0],axis=1)))
            require(all(np.isfinite(v).all() for v in row.values()), 'nonfinite')
            models[name] = {k:v.reshape(168,2,*v.shape[1:]) for k,v in row.items()}
            pins[name] = pin
    require(set(models)=={m+str(s) for m in (*e.ARMS,'clearance','relation','delta_old')
                          for s in a.SEEDS},'missing arm')
    return models,pins


def predictions(v):
    h = v['conditional'][:,:,1:]*v['risk'][:,:,1:,None]
    out = {'peak':v['peak'][:,:,1:], 'pq':h}
    if 'forecast' in v:
        out.update(hit=v['forecast'][...,0], credit=v['forecast'][...,2])
    return out


def proposals(v):
    first = v['site'][:, :, 1:].argmax(-1)
    return dict(predictions(v), risk=np.eye(9)[first]*v['risk'][:, :, 1:, None])


def schedule(signal, eligible, joint):
    """At most one initial ticket per direction. No second paid address."""
    require(signal.shape==(*eligible.shape,9) and eligible.ndim==3, 'shape')
    weights = signal*eligible[...,None]
    if joint:
        value = weights.sum(-2)
    else:
        value = weights.max(-2)
    ix = value.argmax(-1)
    target = np.take_along_axis(weights,ix[...,None,None],-1)[...,0]
    # Tie only among eligible prefixes.
    trigger = np.where(eligible,target,-1).argmax(-1)
    priority = value.max(-1)
    rank = np.zeros_like(ix)
    for family in np.unique(np.arange(len(ix))//28):
        mask = (np.arange(len(ix))[:,None]//28==family)&eligible.any(-1)
        idx = np.flatnonzero(mask)
        seq = idx[np.argsort(-priority.flat[idx], kind='stable')]
        rank.flat[seq] = np.arange(1,len(idx)+1)
    return ix, trigger, priority, rank


def shared(models, base, counts, ids):
    eligible = base[:,:,1:]=='PASS'
    logs, report = [], {}
    for name, v in models.items():
        for signal, value in proposals(v).items():
            for policy in ('solo','reuse','sum'):
                ix, trig, priority, rank = schedule(value,eligible,policy=='sum')
                actual = np.take_along_axis(counts[:,:,1:],ix[...,None,None],-1)[...,0]
                tile = np.take_along_axis(ids,ix[...,None],-1)[...,0]
                eligible_hit = eligible & (actual>0)
                private = np.arange(2)==trig[...,None]
                benefit = eligible_hit & (private if policy=='solo' else True)
                key = '_'.join((name,signal,policy))
                low = v['risk'][:,:,1:]<.5
                result = {}
                for cap in CAPS:
                    active = (rank>0)&(rank<=cap)
                    hit = benefit & active[...,None]
                    result[cap] = dict(calls=int(active.sum()),fixed=int(hit.sum()),
                        fixed_low=int((hit&low).sum()), transfer=int((hit&~private).sum()),
                        remaining=28-int(hit.sum()),family=hit.reshape(6,-1).sum(1).tolist())
                report[key] = result
                for i,s in zip(*np.where((rank>0)&(rank<=max(CAPS)))):
                    logs.append(dict(arm=key, history=i, side=s, family=i//28, rank=rank[i,s],
                        priority=priority[i,s], trigger=1+trig[i,s], tile=tile[i,s],
                        allow06=int(eligible[i,s,0]), allow08=int(eligible[i,s,1]),
                        count06=actual[i,s,0], count08=actual[i,s,1],
                        low06=int(low[i,s,0]), low08=int(low[i,s,1]),
                        fix06=int(benefit[i,s,0]), fix08=int(benefit[i,s,1])))
    return report, logs


def risk_stats(p, y, permit, keys):
    return dict(brier=float(np.mean((p-y)**2)), missed=int(((p<.5)&y).sum()),
                weak_missed=int(((p<.5)&y&permit).sum()),
                **{k:dict(tally=len(pairs),rank=sum(int(p[u]>p[v]) for u,v in pairs),
                          correct=sum(int(p[u]>=.5>p[v]) for u,v in pairs))
                   for k,pairs in keys.items()})


def event_report(p, truth):
    i,s,j = np.indices(truth.shape)
    ok = (p>=.5)==(truth=='PENETRATION')
    ans = {}
    for k,m in dict(contact=truth=='CONTACT',free=truth=='FREE',
                    penetration=truth=='PENETRATION',
                    move06=(j==1)&(i%7==s+5), remove=(i%7==s+1),
                    other_move=(i%7==6-s), paint=(i%7==s+3)).items():
        ans[k] = [int(m.sum()),int((ok&m).sum())]
    return ans


def main(out, root, cache, seg, labels, *pairs):
    models, pins = load(pairs)
    meta = b.replay.m.check(cache,a.s.CACHE)
    ids, = a.s.fit.cf.b.select(cache/'panel.npz', meta['panel'], ('ids',))
    private = b.replay.m.check(labels, b.replay.m.PIN)
    base, = a.s.fit.cf.b.select(labels/'private.npz', private['private'], ('base',))
    # Freeze the deterministic decision maps before reading scoring labels.
    plans = {}
    for name,v in models.items():
        for mode,val in proposals(v).items():
            for joint in (False,True):
                plans[name+'_'+mode+str(int(joint))] = np.stack(
                    schedule(val, base[:,:,1:]=='PASS', joint))
    files = {'plans.npz':b.replay.d.seal(out/'plans.npz',plans)}
    baseline = b.supplemental(labels, ids)
    require(np.array_equal(baseline['base'],base), 'prior')
    data = a.physical(seg, ids)
    counts = data['counts']
    truth, groups = contrast.validate(ids,counts,baseline['truth'])
    permit, danger = base=='PASS',truth=='PENETRATION'
    require((permit&danger).sum()==28 and (base=='REJECT').sum()==368,'population')
    report, actions, future = {}, [], []
    for name,v in models.items():
        p = v['risk']
        outrow = dict(risk=risk_stats(p,danger,permit,groups), cases=event_report(p,truth))
        if 'reverse' in v:
            reverse = v['reverse']
            outrow.update(reverse=risk_stats(reverse,danger,permit,groups),
                          reverse_cases=event_report(reverse,truth),
                          changes=int(((reverse>=.5)!=(p>=.5)).sum()))
        pos = v['site'].argmax(-1)
        chosen = (*np.indices(pos.shape),pos)
        n = counts[chosen]
        alarm, evidence = (p>=.5),(v['peak'][chosen]>=.5)
        outrow['first'] = int((n>0).sum())
        for mode,buy in dict(union=alarm|evidence, evidence=evidence, alarm=alarm,
                             independent=alarm&~evidence).items():
            paid = permit&buy
            outrow[mode] = dict(calls=int(paid.sum()), fixed=int(((n>0)&paid).sum()))
        for i,s,j in np.ndindex(p.shape):
            k = i,s,j
            actions.append(dict(model=name, history=i, side=s, prefix=j, truth=truth[k],
                base=base[k], risk=p[k], reverse=v['reverse'][k] if 'reverse' in v else '',
                tile=ids[i,s,pos[k]], count_if_paid=n[k],source=int(evidence[k])))
        hit = counts[:,:,1:]>0
        residual = danger[:,:,1:,None]&~hit
        credit = hit*permit[:,:,1:,None]/hit.sum(-1,keepdims=True).clip(1)
        prod = p[:,:,1:,None]*v['conditional'][:,:,1:]
        for mode, h, r, c in [('factor',prod,p[:,:,1:,None]-prod,None)]+(
            [('learned',*np.moveaxis(v['forecast'],-1,0))] if 'forecast' in v else []):
            for j in range(2):
                for block,mask in [('all',np.ones_like(permit[:,:,1:])), ('V3_pass',permit[:,:,1:])]:
                    m = mask[:,:,j]
                    def flat(x):
                        return x[:,:,j][m].reshape(-1)
                    x, z = flat(h), flat(r)
                    future.append(dict(model=name,mode=mode,scope=block,prefix=j+1,n=len(x),
                        hits=int(flat(hit).sum()),residual=int(flat(residual).sum()),
                        hit_mse=np.mean((x-flat(hit))**2), residual_mse=np.mean((z-flat(residual))**2),
                        mass_mae=np.mean(abs(x+z-np.repeat(p[:,:,j+1][m],9))),
                        credit_mse='' if c is None else np.mean((flat(c)-flat(credit))**2)))
        report[name]=outrow
    queues, ledger = shared(models,base,counts,ids)
    for title, rows in [('actions',actions),('shared',ledger),('forecast',future)]:
        files[title+'.csv'] = contrast.write(out/(title+'.csv'),rows)
    print(dump(out/'done.json',dict(script=digest(__file__),pins=pins,files=files,
         summary=dump(out/'summary.json',dict(models=report,queues=queues,caps=CAPS)))))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:6]), *sys.argv[6:])
