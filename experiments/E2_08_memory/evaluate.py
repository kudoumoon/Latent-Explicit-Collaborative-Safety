"""Replay only the current packet. Evaluation metadata enters attach() after prediction."""
from dataclasses import asdict
import hashlib
import json
import time
import tracemalloc
import numpy as np
from wms.spatial import Config, SpatialMemory, observe


def array_paths(d):
    return {k:v.tolist() for k,v in d.items()}


def perturb(frames,offers,queries,condition,seed):
    # Slight biases are not corrected by the online module.
    if condition=='clean':
        return frames,offers,queries,0.
    rng=np.random.default_rng(seed+61000)
    sign=rng.choice([-1,1])
    shifted,proposal,checks=[],[],{}
    for t,f in enumerate(frames):
        tform=f['camera_to_world'].copy()
        delta=np.array([0.,sign*.015*t/max(1,len(frames)-1),0.])
        tform[:3,3]+=delta
        z=f['depth']*(1+sign*.005)
        noisy=z+rng.uniform(-.003,.003,z.shape)
        shifted.append(dict(f,depth=noisy,camera_to_world=tform))
        proposal.append({k:p+delta for k,p in offers[t].items()})
        if t in queries:
            checks[t]={k:p+delta for k,p in queries[t].items()}
    assert condition=='perturbed'
    return shifted,proposal,checks,.03


def replay(frames,offers,queries,config,sigma,profile):
    m=SpatialMemory(config)
    rows,events,stored=[],[],[]
    previous=None
    for t,frame in enumerate(frames):
        eye=frame['camera_to_world'][:3,3]
        if previous is not None:
            m.commit('actual',np.stack((previous,eye)))
        previous=eye
        obs=observe(frame,tick=t,seconds=t/5.,meters_per_unit=1.,error_m=sigma,
                    source='projective_rgbd',pose_ok=True)
        if profile:
            tracemalloc.reset_peak()
            before=tracemalloc.get_traced_memory()[0]
        start=time.perf_counter_ns()
        event=m.update(obs,offers[t])
        duration=time.perf_counter_ns()-start
        peak=tracemalloc.get_traced_memory()[1]-before if profile else 0
        assert 'invalid' not in event and event['payload']<=config.limit
        assert not config.reserve or event["secondary"]<=config.reserve
        snap=m.snapshot()
        fingerprint=snap.digest()
        # These are detached forensic samples, never supplied to a future update.
        stored.append((snap.surface.copy(),snap.index.copy()))
        if t in queries:
            answers={}
            for cid,path in queries[t].items():
                if profile:
                    tracemalloc.reset_peak()
                    before=tracemalloc.get_traced_memory()[0]
                start=time.perf_counter_ns()
                ans=snap.query(cid,path)
                ns=time.perf_counter_ns()-start
                if profile:
                    peak=max(peak,tracemalloc.get_traced_memory()[1]-before)
                start=time.perf_counter_ns()
                bounded=snap.query(cid,path,prune=True)
                prune_ns=time.perf_counter_ns()-start
                assert bounded==ans
                answers[cid]=ans
                source=ans['source'] or {}
                assert source.get('tick',t)<=t
                rows.append(dict(tick=t,cid=cid,physical=ans['physical'] or '',gap=ans['gap'],
                    decision=ans['decision'],sufficient=ans['sufficient'],reason=ans['reason'],
                    missing=ans['missing'],required=ans['required'],index_hits=ans['index_hits'],
                    source_tick=source.get('tick'),pixel=source.get('pixel'),
                    xyz=json.dumps(source.get('xyz')),query_ns=ns,prune_ns=prune_ns))
            assert all(snap.query(k,queries[t][k])==answers[k] for k in reversed(queries[t]))
            assert fingerprint==snap.digest()==m.snapshot().digest()
        events.append(dict(**event,snapshot=fingerprint,update_ns=duration,temp_bytes=peak,
                      profiled=int(profile),sensor_bytes=sum(v.nbytes for v in frame.values())))
        del snap
    return rows,events,stored


def touches(points,boxes,tol=.002):
    """Post hoc points within 2 mm of a target box boundary. Never ground truth online."""
    present=np.zeros(len(points),bool)
    for box in boxes:
        lo,hi=np.asarray(box).reshape(2,3)
        d=np.maximum(lo-points,points-hi).max(axis=1)
        present |= abs(d)<=tol
    return present


def attach(rows,events,stored,meta):
    boxes=initial=meta['initial_boxes']
    changed=None
    reference=meta['labels']
    by_tick={}
    for r in rows:
        by_tick.setdefault(r['tick'],[]).append(r)
    for t,(e,(surf,index)) in enumerate(zip(events,stored,strict=True)):
        if str(t) in meta['changes']:
            boxes=meta['changes'][str(t)]
            changed=t
        current=surf['t']==t
        obs=touches(surf['p'],boxes)
        fresh=obs & current
        old=touches(surf['p'],initial)
        e.update(fresh_target=int(fresh.sum()),initial_retained=int(old.sum()),
                 current_retained=int(obs.sum()),changed=int(changed is not None),
                 stale_points=int((old & ~obs & (surf['t']<(changed or 0))).sum()),
                 archive_target=int(touches(index['cell']*.25,initial,.125001).sum()))
        for r in by_tick.get(t,[]):
            ref=reference[str(t)][r['cid']]
            assert np.isfinite(ref)
            xyz=json.loads(r['xyz'])
            stale=False
            if changed is not None and xyz is not None and r['source_tick']<changed:
                p=np.asarray([xyz])
                stale=bool(touches(p,initial)[0] and not touches(p,boxes)[0])
            r.update(ref=ref,stale_source=int(stale),
                     stale_reject=int(stale and ref>=-.001 and r['decision']=='REJECT'))
    visits=[]
    for i,t in enumerate(meta['revisits']):
        end=meta['revisits'][i+1] if i+1<len(meta['revisits']) else len(events)
        first=next((e['tick'] for e in events[t:end] if e['fresh_target']),None)
        visits.append(dict(start=t,delay=None if first is None else first-t,
                     index_at_entry=events[t]['archive_target'],
                     cue_queries=sum(r['index_hits']>0 for r in rows if t<=r['tick']<end),
                     coarse_matches=sum(e['verified'] for e in events[t:end]),
                     fresh_verified=int(first is not None)))
    return visits


def dump(path,d):
    with path.open('x') as f:
        json.dump(d,f,indent=2,allow_nan=False,ensure_ascii=False)


def layout(job, fingerprint=None):
    seed,cfg,folder=job
    from scenes import generate,cases
    folder.mkdir()
    rows,events,visits,executions=[],[],[],[]
    for name in cases(seed):
        frames,offers,queries,meta=generate(seed,name)
        assert meta['prefix_min']>0
        inputs={k:np.stack([f[k] for f in frames]) for k in frames[0]}
        with (folder/(name+'.npz')).open('xb') as f:
            np.savez_compressed(f,**inputs)
        dump(folder/(name+'.json'),dict(metadata=meta,offers=list(map(array_paths,offers)),
                                        queries={str(k):array_paths(v) for k,v in queries.items()}))
        executions.append(dict(seed=seed,scene=name,frames=len(frames),queries=sum(map(len,queries.values())),
                          prefix_min=meta['prefix_min'],executed_candidates=0,visits=len(meta['revisits'])))
        for condition in cfg['conditions']:
            stream,hints,paths,sigma=perturb(frames,offers,queries,condition,seed)
            if fingerprint:
                original=fingerprint(stream,hints,paths)
                executions[-1][condition+'_input_sha256']=original
            for panel in ['arms','tight']:
                if not cfg.get(panel):
                    continue
                configs={k:Config(**v) for k,v in cfg[panel].items()}
                assert len({c.limit for c in configs.values()})==1
                for arm,config in configs.items():
                    fields=dict(seed=seed,scene=name,stratum=meta['stratum'],condition=condition,
                                panel=panel,arm=arm)
                    # Trace every call in the first prespecified layout, no overhead on others.
                    profile=seed==cfg['seeds'][0]
                    if profile:
                        tracemalloc.start()
                    try:
                        batch,trace,samples=replay(stream,hints,paths,config,sigma,profile)
                    finally:
                        if profile:
                            tracemalloc.stop()
                    if fingerprint:
                        assert original==fingerprint(stream,hints,paths)
                    visits.extend(dict(**fields,**v) for v in attach(batch,trace,samples,meta))
                    rows.extend(dict(**fields,**r) for r in batch)
                    events.extend(dict(**fields,**e) for e in trace)
                    if arm=='base' and panel=='arms' and condition=='clean':
                        with (folder/(name+'_witness.npz')).open('xb') as f:
                            np.savez_compressed(f,**{str(t):samples[t][0] for t in queries})
                    del samples
    return rows,events,visits,executions
