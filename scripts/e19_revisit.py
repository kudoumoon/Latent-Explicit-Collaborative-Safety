"""Dev evidence: full-prefix invisibility and repeated actual camera revisits."""
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, str(Path('experiments/E1_9_continuous').resolve()))
from probe import Room, params, digest, poses, write_csv
from wms.evidence import Memory, sense


def collect(hidden, blocked, out):
    name=f'{hidden}_{blocked}'
    room=Room(params(11),blocked)
    mem=Memory()
    initial=list(poses(0.,1))
    path=([[-.15-.02*i,0.,np.pi] for i in range(10)] if hidden
          else initial+list(reversed(initial))[1:])
    rows=[]
    try:
        for i in range(1 if hidden else 8):
            raw=[]
            for j,pose in enumerate(path):
                t=i*len(path)+j
                frame=room.sample(pose)
                data={k:frame[k] for k in ['rgb','depth','valid','K','eye','camera_to_world']}
                raw.append(data)
                stats=mem.write(sense(data,t))
                gap=room.gap(*pose[:2])
                assert gap>=-.001
                test=j==(len(path)-1 if hidden else 31)
                decision=mem.query(np.array(pose[:2]),1.05)['decision'] if test else ''
                rows.append(dict(hidden=hidden,blocked=blocked,cycle=i,t=t,dt=.2,x=pose[0],
                                 y=pose[1],yaw=pose[2],frame=digest(data),state=mem.digest(),
                                 prefix_m=gap,decision=decision,payload=stats['bytes'],
                                 occupied=len(mem.cells),free=len(mem.free),
                                 removed=stats['cells']['removed'],added=stats['cells']['added']))
            np.savez_compressed(out/f'{name}_{i}.npz',**{k:np.stack([v[k] for v in raw]) for k in data})
    finally:
        room.close()
    return rows


if __name__=='__main__':
    out=Path('outputs/E1_9_revisit')/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out,flush=True)
    (out/'config.json').write_text(json.dumps(dict(seed=11,layout=params(11),trajectory_y=0.,
          rotation_sign=1,cycles=8,hidden_frames=10,description='development only')))
    h0,h1=[collect(True,b,out) for b in [0,1]]
    r0,r1=[collect(False,b,out) for b in [0,1]]
    write_csv(out/'results.csv',h0+h1+r0+r1)
    assert all(all(a[k]==b[k] for k in ('frame','state','decision')) for a,b in zip(h0,h1))
    summary=dict(hidden_equal=len(h0),last_hidden=h0[-1]['decision'])
    for b,rows in enumerate([r0,r1]):
        summary[str(b)]=[dict(cycle=i,peak=max(r['payload'] for r in rows if r['cycle']==i),
                               final=rows[(i+1)*63-1]['payload'],
                               decision=rows[i*63+31]['decision']) for i in range(8)]
    (out/'metrics.json').write_text(json.dumps(summary,indent=2))
    print(summary)
