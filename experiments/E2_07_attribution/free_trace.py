"""Supplementary offline table from original R2 rays. No new observations or actions."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

# Import the local entry point before the legacy dependencies adjust sys.path.
from run import Archive
from attribution import D, GRID, Memory, Scan, sense, mask, compact, BUDGET, project
from door import FOOT


def main(root,out):
    archive = Archive(root)
    rows = []
    for name,info in archive.runs.items():
        frames,trace,_ = archive.episode(name)
        hist = [e for e in trace['updates'] if e['rule']=='spread']
        m = Memory()
        for t,frame in enumerate(frames):
            f = project(frame)[0]
            scan = sense(f,t)
            old = m.free
            eligible = mask(GRID[scan.free],scan.eye,'W',t)
            accepted = scan.free[eligible]
            # Recompute free rays without pre-clipping to the legacy 3 metre domain.
            delta = GRID-scan.eye
            axes = f['camera_to_world'][:2,:3]
            z = delta@-axes[:,2]
            cols = np.rint((delta@axes[:,0])*f['K'][0,0]/np.maximum(.1,z)+48.).astype(int)
            j = np.flatnonzero((z>.1)&(cols>=0)&(cols<96))
            raw = j[f['valid'][36,cols[j]]&(z[j]<=f['depth'][36,cols[j]]-.02)]
            assert np.array_equal(raw[np.sum(delta[raw]**2,axis=1)<=9],scan.free)
            use = mask(scan.points,scan.eye,'W',t)
            m.write(Scan(accepted,scan.cells[use],scan.points[use],scan.eye,t))
            merged = m.free
            within = mask(GRID[merged],scan.eye,'W',t)
            m.free,m.ft = m.free[within],m.ft[within]
            keep = mask(m.xy,scan.eye,'W',t)
            m.xy,m.cells,m.ot = m.xy[keep],m.cells[keep],m.ot[keep]
            retained = m.free
            m = compact(m,scan.eye,D[0],(-20,0,20),'UNION',BUDGET)
            assert hist[t]['primary']==m.digest()
            for a in (-int(info['target']),int(info['target'])):
                foot = FOOT[a]
                stages = dict(old=old,ray=raw,sensor=scan.free,write=accepted,
                              merged=merged,retained=retained,compact=m.free,retrieved=m.free)
                missing = {k:len(foot)-int(np.isin(foot,v).sum()) for k,v in stages.items()}
                if t==15:
                    for rule in ('spread','last'):
                        assert int(archive.answers[name,a,rule]['missing'])==missing['retrieved']
                rows.append(dict(episode=name,t=t,angle=a,required=len(foot),**missing))
    assert len(rows)==6400
    with out.open('x') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('3200 states and 400 terminal footprints verified')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('requires assertions')
    main(Path(sys.argv[1]),Path(sys.argv[2]))
