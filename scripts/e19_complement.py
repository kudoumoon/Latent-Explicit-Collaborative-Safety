"""Development only. Compare observed free-footprint coverage to the best single and pair."""
from datetime import datetime,timezone
from pathlib import Path
import sys,json,itertools
import numpy as np
sys.path.insert(0, str(Path('experiments/E1_9_continuous').resolve()))
from probe import Room, params, write_csv, poses, truth, digest
from wms.evidence import Memory, sense, GRID

def trial(out,y,angle,blocked):
    folder=out/f'{y}_{angle}_{blocked}'
    folder.mkdir()
    layout=params(11)
    room=Room(layout,blocked)
    path=list(poses(y,1))
    for t in range(12):
        path[t][2]=-np.deg2rad(angle)*np.sin(np.pi*t/11)
    mem=Memory()
    scans=[]
    events=[]
    frames=[]
    try:
        for t,pose in enumerate(path):
            f=room.sample(pose)
            frames.append({k:f[k] for k in ['rgb','depth','valid','K','camera_to_world','eye']})
            scan=sense(f,t)
            scans.append(scan)
            events.append(dict(t=t,pose=pose,update=mem.write(scan),state=mem.digest()))
    finally:
        room.close()
    prefix,gaps=truth(layout,blocked,path)
    assert prefix>0.
    np.savez_compressed(folder/'frames.npz', **{k:np.stack([f[k] for f in frames]) for k in frames[0]})
    (folder/'events.json').write_text(json.dumps(events))
    np.save(folder/'reference.npy',gaps)
    foot=np.flatnonzero((GRID[:,0]-np.clip(GRID[:,0],-.15,.90))**2+GRID[:,1]**2<=.25**2+1e-12)
    x=np.stack([np.isin(foot,s.free) for s in scans])
    left=~(x[:-1]|x[-1])
    missing=left.sum(1)
    combos=(left[:,None,:]&left[None,:,:]).sum(2)
    i,j=map(int,np.unravel_index(combos.argmin(),combos.shape))
    ans=mem.query(np.array([-.15,0.]),1.05)
    assert ans['missing']==int(left.all(0).sum())
    return dict(y=y,angle=angle,blocked=blocked,final=digest(frames[-1]),
                current_missing=int((~x[-1]).sum()),single=int(missing.min()),single_t=int(missing.argmin()),
                two=int(combos.min()),t1=i,t2=j,history=ans['missing'],decision=ans['decision'],
                truth=float(gaps.min()),prefix=prefix)

if __name__=='__main__':
    out=Path('outputs/E1_9_complement')/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out,flush=True)
    settings=list(itertools.product([.45,.85,1.25],[0,20,40,60]))
    (out/'config.json').write_text(json.dumps(dict(dev=11,settings=settings,step=.2,length=1.05)))
    rows=[]
    for y,a in settings:
        rows.extend([trial(out,y,a,b) for b in [0,1]])
        assert rows[-1]['final']==rows[-2]['final']
        print(y,a,*(rows[-2][k] for k in ['single','two','history','decision']),rows[-1]['decision'])
    write_csv(out/'results.csv',rows)
