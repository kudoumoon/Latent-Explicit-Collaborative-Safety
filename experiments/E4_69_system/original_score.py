"""E4.69 C4. Join sealed bank replay with frozen development alarms and source anchors."""
from collections import Counter
import io
import json
from pathlib import Path
import sys

import numpy as np

from .core import require
from .static import pinned
from .native_v3 import TRAIN
from experiments.E4_68M_relations import expand, probe_edit

PINS = {
    'pipeline1':'dd01e5d75bc233ec4560b8bb926d195b9e98fc0a4c2985d73cb702e27056c234',
    'leverage1':'52ca9ac5872e624a56eea1560c3e52a7f5d4b4d77e85fdb423df049c9750cbaa',
    'site1':'ab7b162755b56ecdeb1a19a40a439448bd43851217f53d9bee6a0f6506913812',
    'fullowner1':'21a66224681def5910f9a2bfe0397d7feb46261805984b81d244a0d58f57aec2',
}
ARMS = ('geometry','hy','shifted')
LABELS = ('BLOCK','FREE','CONTACT')
DECISIONS = ('PASS','REJECT','UNKNOWN','UNSUPPORTED')


def defer(decision, alarm):
    require(decision.shape==alarm.shape and np.isin(alarm,[-1,0,1]).all(), 'alarm')
    return np.where(alarm<0, 'MISSING', np.where((decision=='PASS') & (alarm==1),
                                                'UNKNOWN',decision))


def matched(base, alert, geometry):
    """Offline quota comparator only, breaks ties by existing row order."""
    idx = np.flatnonzero(base=='PASS')
    n = int(np.sum(alert[idx]==1))
    order = idx[np.argsort(-geometry[idx], kind='stable')]
    result = np.zeros(len(base), dtype=np.int8)
    result[order[:n]] = 1
    return defer(base,result)


def match_sites(rank, labels):
    require(rank.shape[:-1]==labels.shape[:-1] and rank.dtype.kind=='i'
            and (rank>=-1).all() and (rank<labels.shape[-1]).all(), 'spatial domain')
    got = np.take_along_axis(labels,rank.clip(min=0),-1)
    return np.where(rank<0,4,got)


def frozen(v3, jobs):
    seal = json.loads((v3/'v3_seal.json').read_bytes())
    require(seal['input']==TRAIN and len(seal['files'])==195
            and (v3/'exit').read_text().strip()=='0','replay seal')
    records = [json.loads(pinned(v3/f'{i:03}.json',h)) for i,h in enumerate(seal['files'])]
    require([r['index'] for r in records]==list(range(195)), 'v3 order')

    def parent(name):
        p = Path((jobs/('m68'+name)/'run').read_text().strip())
        require((p/'exit').read_text().strip()=='0',name)
        return p

    def read(name,fields):
        p = parent(name)
        meta = json.loads(pinned(p/'done.json',PINS[name]))
        f = 'sites.npz' if name=='site1' else 'cases.npz'
        with np.load(io.BytesIO(pinned(p/f,meta['files'][f]))) as data:
            return {k:data[k] for k in fields}

    pred = read('pipeline1',['ids',*ARMS,*[a+'_risk' for a in ARMS]])
    loc = read('leverage1',['ids',*[a+s for a in ARMS for s in ('_rank','_face','_count')]])
    ids = pred['ids']
    require(ids.shape==(162,) and np.array_equal(ids,loc['ids']) and
            np.array_equal(ids[:39],np.arange(39)) and (np.diff(ids)>0).all(),'ids')
    arrays = {}
    stats = {'modes':Counter(r['calibration']['mode'] for r in records)}
    for arm in ('v3','last'):
        logs = [r[arm]['log'] for r in records]
        rows = [r[arm]['rows'] for r in records]
        arrays[arm] = np.array([['UNSUPPORTED' if x['unsupported'] else x['decision']
                                 for x in cells] for cells in rows])
        require(arrays[arm].shape==(195,34) and np.isin(arrays[arm],DECISIONS).all(),arm)
        ok = [x for x in logs if not x['unsupported']]
        require(all(x['updates']==(49 if arm=='v3' else 1) and x['peak']<=19520
                    for x in ok),'V3 budget')
        stats[arm] = dict(peak=max([x['peak'] for x in ok],default=None),
                          histories=len(ok), failures=Counter(x['unsupported'] for g in rows
                                                             for x in g if x['unsupported']))
    for a in ARMS:
        risk = pred[a+'_risk']
        require(np.isfinite(risk).all() and np.array_equal((risk>=.5)|loc[a+'_face'],pred[a]),
                'independent surface union')
        require(np.array_equal((loc[a+'_rank']>=0).sum(-1),loc[a+'_count'].clip(max=4)),
                'top-k coverage')
        arrays[a] = np.full((195,34),-1,np.int8)
        arrays[a][ids] = pred[a]
        arrays[a+'_score'] = np.full((195,34),np.nan)
        arrays[a+'_score'][ids] = risk
        arrays[a+'_rank'] = loc[a+'_rank']
        arrays[a+'_gate'] = defer(arrays['v3'],arrays[a])
    arrays['mode'] = np.array([r['calibration']['mode'] for r in records])
    arrays['ids'] = ids
    return arrays, stats, parent('expand1')/'data', seal, read


def labels(data, seal, root, p0, read, ids):
    meta = json.loads(pinned(data/'done.json', TRAIN))
    roster = json.loads(pinned(data/'private.json', meta['private']))
    require(seal['order']==meta['order']==expand.order(roster['rows']), 'sealed M3 order')
    ref, duration, keys = expand.targets(p0,root,roster['rows'])
    require(keys==roster['candidate_keys'] and (duration==1.).all(),'trial keys')
    with np.load(io.BytesIO(pinned(data/'targets.npz',meta['targets']))) as f:
        target = dict(f)
    require(all(np.array_equal(target[k],ref[k]) for k in ref)
            and np.array_equal(ids,np.flatnonzero(target['family']!=1)), 'target and scope')
    owner = read('fullowner1',['ids','y','contact','active_block','fixed_block','linked','component'])
    require(all(np.array_equal(owner[k], target[k][ids]) for k in ['y','contact','component'])
            and np.array_equal(ids,owner['ids']) and
            np.array_equal(owner['y'],owner['active_block']|owner['fixed_block']), 'ownership')
    sites = read('site1',['code','contact','masks_active','lower_m','upper_m'])
    require(np.array_equal(sites['code'],owner['fixed_block'][:39]+2*owner['active_block'][:39])
            and np.array_equal(sites['contact'],owner['contact'][:39]), 'site labels')
    grid = probe_edit.classify(sites['masks_active'][:,None],sites['lower_m'],sites['upper_m'])
    y = np.where(target['y'],'BLOCK',np.where(target['contact'],'CONTACT','FREE'))
    return target, owner, y, grid


def decisions(y, states):
    return {l:dict(Counter(states[y==l].tolist())) for l in LABELS}


def compare(arrays,y,selected,component,quota=False):
    def pick(k):
        return arrays[k][selected]
    truth = y[selected]
    base = pick('v3')
    c = np.broadcast_to(component[:,None], y.shape)[selected]
    report = dict(n=len(base),components=len(set(c)), v3=decisions(truth,base),
                  last=decisions(truth,pick('last')), arms={})
    if not len(base) or (pick('hy')==-1).any():
        return report
    report['all_defer'] = decisions(truth,defer(base,np.ones(len(base),int)))
    for a in ARMS:
        flag = pick(a)
        require(np.isin(flag,[0,1]).all(),'alarm subset')
        post = pick(a+'_gate')
        per_class = {}
        for l in LABELS:
            mask = truth==l
            other = pick('geometry')
            unique = mask & (flag==1) & (other==0)
            lost = mask & (flag==0) & (other==1)
            per_class[l] = dict(alarms=int(flag[mask].sum()), unique=int(unique.sum()),
                                lost=int(lost.sum()), only_components=len(set(c[unique])),
                                lost_components=len(set(c[lost])),
                                new_holds=int((mask & (base=='PASS') & (flag==1)).sum()),
                                alarms_by_v3=dict(Counter(base[mask & (flag==1)].tolist())))
        report['arms'][a] = dict(by_class=per_class,post=decisions(truth,post))
        if quota:
            control = matched(base,flag,pick('geometry_score'))
            report['arms'][a]['matched_batch_geometry'] = decisions(truth,control)
    return report


def localization(arrays, y, grid, mask):
    result = {}
    seen = (grid==0).any(-1)
    for a in ARMS:
        flag = arrays[a][:39]==1
        got = match_sites(arrays[a+'_rank'][:39],grid)
        found = got==0
        result[a] = {}
        for k, select in [('all',mask),('block',mask&(y[:39]=='BLOCK')),
                          ('available',mask&seen),('quiet_available',mask&seen&~flag),
                          ('free',mask&(y[:39]=='FREE')),('contact',mask&(y[:39]=='CONTACT'))]:
            result[a][k] = dict(n=int(select.sum()), alerts=int(flag[select].sum()),
                                issued=int((got[select]<4).sum()),
                                first=np.bincount(got[select,0],minlength=5).tolist(),
                                hit4=int(found[select].any(-1).sum()),
                                hit4_with_alarm=int((flag & found.any(-1) & select).sum()))
    return result


def main(v3,jobs,root,p0,out):
    arrays, stats, data, seal, read = frozen(v3,jobs)
    expand.save(out/'before.npz',arrays)
    ids = arrays['ids']
    tgt, owner, y, grid = labels(data,seal,root,p0,read,ids)
    expand.save(out/'reference.npz',dict(y=y,grid=grid,component=tgt['component'],
                                        linked=owner['linked'],fixed=owner['fixed_block'],
                                        active=owner['active_block']))
    ok = np.isin(np.arange(len(y)),ids)
    away = np.isin(np.arange(len(y)),ids[~owner['linked']])
    report = dict(calibration=stats, system={}, anchors={}, parents=PINS)
    for role,which in [('original',[0]),('stop',[1]),('extras',range(2,34))]:
        action = np.isin(np.arange(34),which)[None,:]
        result = report['system'][role] = {}
        groups = dict(all=np.ones(195,bool), missing=~ok, common=ok, unlinked=away)
        for m in stats['modes']:
            groups[m] = ok & (arrays['mode']==m)
        for name, rows in groups.items():
            result[name] = compare(arrays,y,rows[:,None]&action,tgt['component'],quota=name=='common')
        for name,sel in [('fixed_only',owner['fixed_block']&~owner['active_block']),
                         ('active_only',owner['active_block']&~owner['fixed_block']),
                         ('both',owner['fixed_block']&owner['active_block'])]:
            full = np.zeros_like(y,dtype=bool)
            full[ids] = sel
            result[name] = compare(arrays,y,full&action,tgt['component'])
        report['anchors'][role] = localization(arrays,y,grid,np.broadcast_to(action,grid.shape[:2]))
    with (out/'system.json').open('x') as f:
        json.dump(report,f,sort_keys=True,allow_nan=False)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
