"""M77 support census. Input: m68site1 directory, signed digest as second argument."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np


def tally(t, group):
    h,k = np.array([(i+a,i+b) for i in range(0,39,3) for a,b in ((0,1),(0,2),(1,2))]).T
    assert np.array_equal(group[h],group[k]) and np.array_equal(t[h]==3,t[k]==3)
    active = t[h]!=3
    known = (t[h]<2) & (t[k]<2)
    delta = np.where(known,t[k]-t[h],0)
    report = []
    for label,mask in [('P/P',(t[h]==0)&(t[k]==0)), ('P/N',delta==1), ('N/P',delta==-1),
                       ('N/N',(t[h]==1)&(t[k]==1)), ('unknown',active & ~known),
                       ('opposite sites',(delta==1).any(2)&(delta==-1).any(2)),
                       ('opposite actions',(delta==1).any(1)&(delta==-1).any(1))]:
        report.append([label,int(mask.sum()),len(np.unique(group[h[mask.any(axis=tuple(range(1,mask.ndim)))]]))])
    v=t.reshape(13,3,34,-1)
    eligible=(v<2).all(1) & (v==0).any(1) & (v==1).any(1)
    return dict(counts=report, eligible=int(eligible.sum()), original=int(eligible[:,0].sum()),
                actions=int(eligible.any(2).sum()), groups=len(np.unique(group[::3][eligible.any((1,2))])))


if __name__ == '__main__':
    root=Path(sys.argv[1])
    b=(root/'done.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()==sys.argv[2]
    assert hashlib.sha256((root/'sites.npz').read_bytes()).hexdigest()==json.loads(b)['files']['sites.npz']
    with np.load(root/'sites.npz',allow_pickle=False) as z:
        lo,hi = z['lower_m'], z['upper_m']
        active=z['masks_active'][:,None]
        assert np.array_equal(np.broadcast_to(active,lo.shape),np.isfinite(lo))
        state=np.select([hi<-.001,lo>.001,active],[0,1,2],default=3)
        print(json.dumps(dict(site=sys.argv[2],**tally(state,z['component']))))
