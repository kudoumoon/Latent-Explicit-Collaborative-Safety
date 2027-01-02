"""C43. Conditional, time-aligned penetration warnings from purchased depths only."""
from pathlib import Path
import csv
import io
import json
import sys
import zipfile
import numpy as np

from . import strips
from .window import checked, require, write

MATCH = ('core','original','spread','hy','multi_geometry','multi_hy','multi_shifted',
         'multi_geometry_static','multi_hy_static','multi_hy_novote')
OTHER = ('core','original','center','spread')
SPEED = (0.,.1,.5)
ERROR = (0.,.01)
T = np.arange(25)
MISSING = 'missing'


def loads(path,pin):
    return json.loads(checked(path.read_bytes(),pin))


def bookings(bank):
    arc = bank/'archive_c2935'
    paid = loads(arc/'e469bands1/ledger.json',
        'e03a4dce2a950377d494e9706067c1817097b5b44cd40ee596615b87e7e9acb1')
    paid[MISSING] = loads(arc/'e469strips1/ledger.json',
        'f3716b39bc3d4e0c47da33acc36d8d636238fbf767497af776fff82373702d93')[MISSING]
    scores = loads(bank/'archive_c23/e469hy1/sealed.json',
        'd5d710a93c3c4f945f114b1ee70b74d166158994583503f7aaf9a0f4e5ba9874')
    schedule = [{} for _ in range(40)]
    for f,group in paid.items():
        for r in group:
            i = r['i']
            require((scores[i] is None)==(f==MISSING) and f not in schedule[i],'fold')
            signals = {} if f==MISSING else {k:scores[i][int(f)][k]['prob']
                       for k in ('geometry','hy','shifted')}
            columns = {m:r['detail'][m]['columns'] for m in (OTHER if f==MISSING else MATCH)}
            for m,cols in columns.items():
                require(len(cols)==17 and all(len(x)==len(set(x))==(32 if m=='core' else 64)
                        and x[:32]==y and min(x)>=0 and max(x)<624
                        for x,y in zip(cols,columns['core'],strict=True)),'orders')
            schedule[i][f] = (columns,signals)
    require(sum(len(g)==4 for g in schedule)==16 and
            sum(list(g)==[MISSING] for g in schedule)==24,'full cohort')
    return schedule


def physical(z,cols,k,pose,origin,motion):
    """Per arrival tick, minimum axis distance and corresponding pixel. No labels."""
    require(z.shape==(360,len(cols)) and np.isfinite(z).all() and (z>=0).all(),'depth')
    y,x = np.nonzero(z>0)
    if not len(y):
        return np.full(25,np.inf),np.full(25,-1)
    u = np.asarray(cols)[x]
    rays = np.stack([u,y,np.ones(len(y))],axis=1)@np.linalg.inv(k).T
    xyz = rays*z[y,x,None]@pose[:3,:3].T+(pose[:3,3]-origin)
    # Vertical capsule axis centered on the proposed camera path.
    dx,dz = xyz[:,0],xyz[:,2]
    dy = np.maximum(abs(xyz[:,1])-.30,0.)
    path = T[:,None]/24*motion
    nearest = []
    for a,b in path:
        sq = (dx-a)**2+(dz+b)**2+dy**2
        idx = sq.argmin()
        nearest.append((np.sqrt(sq[idx]),int(y[idx]*624+u[idx])))
    dist,pixel = zip(*nearest)
    return np.asarray(dist),np.asarray(pixel)


def paired(previous,current,t,v=.1,e=.01):
    """Both frames must support penetration at the very same future tick."""
    require(2<=t<=17,'paired clock')
    if previous is None or current is None:
        return None
    future = T[t+4:]
    limit = np.minimum((.199-e-previous[0][future])*24/(future-t+1),
                       (.199-e-current[0][future])*24/(future-t))
    ids = np.flatnonzero(limit>v)
    if not len(ids):
        return None
    j = int(future[ids[0]])
    return dict(t=t,j=j,lead=j-t-4,critical=float(limit[ids[0]]),
                pixel=[int(r[1][j]) for r in (previous,current)])


def series(root,bank):
    keys = loads(bank/'archive_c1/e469prepare2/keys.json',
        'ae0277f919556332b7d0a591912004954bfd07005d658391c35b5ede08aa5fa4')
    listing = checked((root/'samples.csv').read_bytes(),strips.INDEX)
    rows = [r for r in csv.DictReader(io.StringIO(listing.decode('utf-8-sig')))
            if r['protocol']=='core' and r['direction']=='P1' and r['pool']=='v1_main']
    with zipfile.ZipFile(io.BytesIO(checked((root/'P1/records.zip').read_bytes(),strips.ARCHIVE))) as z:
        inventory = json.loads(z.read('inventory.json'))
    pins = {r['id']:inventory[r['id']]['sha256'] for r in rows}
    checked(json.dumps(pins,sort_keys=True).encode(),strips.CORE)
    require(len(rows)==10,'ten groups')
    for g,r in enumerate(rows):
        with zipfile.ZipFile(io.BytesIO(checked((root/r['path']).read_bytes(),pins[r['id']]))) as z:
            notes = sorted(json.loads(z.read('notes.json')),key=lambda n:n['i'])
            require(len(notes)==4,'cells')
            for j,note in enumerate(notes):
                i = 4*g+j
                key = keys[i]
                require((key['group'],key['history'],key['action'])==(g,j//2,j%2)
                        and note['i']==j and note['label']==key['truth'],'mapped request')
                src = checked(z.read('inputs/history%d.npz'%(j//2)),key['fingerprint'])
                with np.load(io.BytesIO(src)) as f:
                    pose,k = f['camera'][-1],f['K']
                    path = f['trajectory'][key['slot']]
                require(path.shape==(25,2) and np.max(abs(path-T[:,None]/24*path[-1]))<1e-8
                        and np.max(abs(path[-1]-note['act']))<1e-8,'linear motion')
                with np.load(io.BytesIO(checked(z.read(note['file']),note['sha']))) as f:
                    c,zs = f['camera'][:18],f['depth_m'][:18]
                    require(np.array_equal(f['tick'][:18],T[:18]) and
                            np.max(abs(f['t_s'][:18]-T[:18]/24))<1e-7 and
                            np.array_equal(f['valid_mask'][:18],zs>0) and
                            zs.shape==(18,360,624) and np.max(abs(c[0]-pose))<1e-6 and
                            np.max(abs(c[:,1,3]-1))<1e-6,'stream')
                delta = c[:,:3,3]-pose[:3,3]
                err = float(np.max(abs(delta[:,[0,2]]-path[:18]*[1,-1])))
                require(err<1e-4,'path drift')
                yield i,zs,c,k,path[-1],err,note


def routes(zs,c,k,motion,orders):
    cache = {}
    for name,cols in orders.items():
        obs = {}
        for t,ids in enumerate(cols,1):
            key = t,tuple(ids)
            if key not in cache:
                cache[key] = physical(zs[t][:,ids],ids,k,c[t],c[0,:3,3],motion)
            obs[t] = cache[key]
        for v in SPEED:
            for e in ERROR:
                hits = [paired(obs[t-1],obs[t],t,v,e) for t in range(2,18)]
                yield dict(arm=name,v=v,e=e,hits=[x for x in hits if x],paid=360*17*len(cols[0]))


def metrics(rows):
    block = [r for r in rows if r['blocked']]
    free = [r for r in rows if not r['blocked']]
    return dict(n=len(rows),block=len(block),warn=sum(bool(r['hits']) for r in block),
                timely=sum(r['timely'] for r in block),early=sum(r['early'] for r in block),
                false=sum(bool(r['hits']) for r in free),paid=sum(r['paid'] for r in rows),
                robust1=sum(r['stable1'] for r in block),robust2=sum(r['stable2'] for r in block))


def score(row,note):
    hits = row['hits']
    ok = bool(hits and hits[0]['t']+4 in note['issue'])
    row.update(blocked=note['label']=='BLOCK',timely=ok,early=ok and hits[0]['lead']>0)
    for width in (1,2):
        def timely(start):
            first = next((x for x in hits if x['t']<start or x['t']>start+width),None)
            return bool(first and first['t']+4 in note['issue'])
        row['stable'+str(width)] = all(timely(a) for a in range(1,19-width))


def run(out,root,bank):
    plans = bookings(bank)
    ledger,notes = [],[]
    for i,z,c,k,m,err,note in series(root,bank):
        notes.append(note)
        for fold,(orders,_) in plans[i].items():
            for r in routes(z,c,k,m,orders):
                ledger.append(dict(i=i,fold=fold,drift=err,**r))
        print(i,flush=True)
    require(len(ledger)==(16*4*len(MATCH)+24*len(OTHER))*6,'full panel')
    write(out/'signals.json',ledger)
    groups = {}
    for r in ledger:
        score(r,notes[r['i']])
        groups.setdefault('/'.join(map(str,(r['fold'],r['arm'],r['v'],r['e']))),[]).append(r)
    write(out/'ledger.json',ledger)
    write(out/'summary.json',{k:metrics(v) for k,v in groups.items()})


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
