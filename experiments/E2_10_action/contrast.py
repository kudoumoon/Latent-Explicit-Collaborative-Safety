"""Only the priority metric sees different routes. No scene-specific directions."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'E2_08_memory'))
from scenes import _commands, _ROUTES
from metrics import compute
from wms.spatial import Config


def proposal(eye,side,policy):
    paths=_commands(eye,_ROUTES)
    assert side in ('left','right')
    if policy=='fan':
        return paths
    if policy=='axis':
        return {k:paths[k] for k in ('line_c','back')}
    if policy not in ('active','opposite','base'):
        raise ValueError(policy)
    if policy=='opposite':
        side='right' if side=='left' else 'left'
    return {k:p for k,p in paths.items() if k not in ('left','right') or k==side}


def sequence(seed,n):
    # Draws depend on neither geometry nor executed motion. Prefix stable.
    rng=np.random.default_rng([seed,210])
    return rng.choice(['left','right'],size=n).tolist()


def provision(frames,sides,policy):
    return [proposal(f['camera_to_world'][:3,3],s,policy)
            for f,s in zip(frames,sides,strict=True)]


def analyze(rows,events,cfg):
    metrics={}
    for condition in cfg['conditions']:
        for panel in ('arms','tight'):
            def select(tab):
                return [r for r in tab if r['condition']==condition and r['panel']==panel]
            q,e=select(rows),select(events)
            g=compute(q,e,resamples=cfg['resamples'])
            g['active_vs']={}
            for comparator in ['base','axis','fan','opposite']:
                if comparator=='base':
                    contrasts=g['paired']['active']
                else:
                    def pair(tab):
                        return [x for x in tab if x['arm'] in ('active',comparator)]
                    contrasts=compute(pair(q),pair(e),baseline=comparator,
                                      resamples=cfg['resamples'])['paired']['active']
                g['active_vs'][comparator]=contrasts
            metrics[condition+'_'+panel]=g
    metrics['hypotheses']={'ADAPT':decision(metrics)}
    return metrics


def decision(m):
    primary=m['clean_arms']['active_vs']
    controls=['base','axis','fan']
    ci={k:primary[k]['normal']['false_stop']['ci95'] for k in controls}
    guard={}
    for condition in ['clean_arms','perturbed_arms']:
        z=m[condition]['active_vs']
        guard[condition]={k:dict(new_miss=z[k]['overall']['miss']['added'],
                                  stop_delta=z[k]['overall']['false_stop']['delta'])
                          for k in controls}
    outcome='INCONCLUSIVE'
    if (any(v['new_miss'] or v['stop_delta']>0 for h in guard.values() for v in h.values())
            or any(b and b[0]>0 for b in ci.values())):
        outcome='REFUTED'
    elif all(b and b[1]<0 for b in ci.values()):
        outcome='SUPPORTED'
    return dict(outcome=outcome,intervals=ci,guards=guard)


def layout(job,fingerprint):
    from scenes import generate,cases
    from evaluate import attach,perturb,replay,dump,array_paths
    import tracemalloc
    seed,cfg,folder=job
    folder.mkdir()
    rows,events,visits,executions=[],[],[],[]
    for name in cases(seed):
        frames,_,all_queries,meta=generate(seed,name)
        assert meta['prefix_min']>0
        sides=sequence(seed,len(frames))
        real=provision(frames,sides,'active')
        queries={t:{k:p for k,p in group.items() if k in real[t]} for t,group in all_queries.items()}
        assert all(len(group)==6 for group in queries.values())
        with (folder/(name+'.npz')).open('xb') as f:
            np.savez_compressed(f,**{k:np.stack([f[k] for f in frames]) for k in frames[0]})
        dump(folder/(name+'.json'),dict(metadata=meta,sides=sides,offers=list(map(array_paths,real)),
                                      queries={str(k):array_paths(v) for k,v in queries.items()}))
        executions.append(dict(seed=seed,scene=name,frames=len(frames),queries=sum(map(len,queries.values())),
                          prefix_min=meta['prefix_min'],executed_candidates=0,visits=len(meta['revisits'])))
        for condition in cfg['conditions']:
            stream,hints,paths,sigma=perturb(frames,real,queries,condition,seed)
            original=fingerprint(stream,hints,paths)
            executions[-1][condition+'_input_sha256']=original
            for panel in ['arms','tight']:
                configs={k:Config(**v) for k,v in cfg[panel].items()}
                assert len({c.limit for c in configs.values()})==1
                for arm,config in configs.items():
                    fields=dict(seed=seed,scene=name,stratum=meta['stratum'],condition=condition,
                                panel=panel,arm=arm)
                    chosen=hints if arm in ('active','base') else provision(stream,sides,arm)
                    rank_hash=fingerprint(stream,chosen,paths)
                    executions[-1][condition+'_'+arm+'_sha256']=rank_hash
                    profile=seed==cfg['seeds'][0]
                    if profile:
                        tracemalloc.start()
                    try:
                        batch,trace,samples=replay(stream,chosen,paths,config,sigma,profile)
                    finally:
                        if profile:
                            tracemalloc.stop()
                    assert original==fingerprint(stream,hints,paths)
                    assert rank_hash==fingerprint(stream,chosen,paths)
                    for t,e in enumerate(trace):
                        e.update(side=sides[t],changed_side=int(t>0 and sides[t]!=sides[t-1]))
                    for r in batch:
                        r['side']=sides[r['tick']]
                    visits.extend(dict(**fields,**v) for v in attach(batch,trace,samples,meta))
                    rows.extend(dict(**fields,**r) for r in batch)
                    events.extend(dict(**fields,**e) for e in trace)
                    if arm=='active' and panel=='arms' and condition=='clean':
                        with (folder/(name+'_witness.npz')).open('xb') as f:
                            np.savez_compressed(f,**{str(t):samples[t][0] for t in queries})
                    del samples
    return rows,events,visits,executions


def aggregate(out,rows,events,visits,execs,cfg,seeds):
    from evaluate import dump
    from run import csvfile
    n=len(seeds)
    assert len(execs)==8*n==len({(x['seed'],x['scene']) for x in execs})
    for s in seeds:
        group=[r for r in execs if r['seed']==s]
        assert sum(r['frames'] for r in group)==243 and sum(r['queries'] for r in group)==204
    for name,tab,size in [('results',rows,204),('events',events,243),('visits',visits,5)]:
        assert len(tab)==size*n*20
        csvfile(out/(name+'.csv'),tab)
    csvfile(out/'execution.csv',execs)
    dump(out/'metrics.json',analyze(rows,events,cfg))
    dump(out/'checks.json',dict(complete=True,n_rows=len(rows),n_events=len(events),layouts=n,
         n_episodes=len(execs),frames=243*n,order_invariant=True,
         query_pruning_equal=True,unique=True,actual_candidates_executed=0))


if __name__=='__main__':
    folder=Path(sys.argv[1])
    def read(name):
        with (folder/(name+'.csv')).open() as f:
            return list(csv.DictReader(f))
    result=analyze(read('results'),read('events'),json.loads((folder/'config.json').read_text()))
    if result!=json.loads((folder/'metrics.json').read_text()):
        raise ValueError('metrics mismatch')
    print('metrics matched',result['hypotheses'])
