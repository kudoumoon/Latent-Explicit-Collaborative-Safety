"""Post-hoc examples of mutually incompatible probabilities, no parameter selection."""
import sys
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

root=Path(sys.argv[1])
assert sha256((root/'coupling.npz').read_bytes()).hexdigest()=='6bff2b6bac6c9ce0a2e0b45ae8e1efca351342dfa2acab14d28c888ed4d603f3'
with np.load(root/'coupling.npz',allow_pickle=False) as z:
    h,i,l,r,ok,t=[z[k] for k in ('history','site_index','first','second','known','pair_state')]
    lookup={(h[u]//3,i[u],h[u]%3,h[v]%3):k for k,(u,v) in enumerate(zip(l,r))}
    rows=np.array([[j,lookup[g,s,0,2],lookup[g,s,1,2]] for (g,s,u,v),j in lookup.items() if (u,v)==(0,1)])
    out={}
    for name in ('joint','endpoint','constant','geometry','rgbd','pseudo'):
        p=z[name][rows]
        d=p[...,1]+p[...,2]
        gap=np.maximum(2*d.max(1)-d.sum(1),d.sum(1)-2.)
        use=ok[rows].all(1)
        bad=(gap>1.e-9)&use
        groups=z['group'][rows[:,0]]
        cells=[]
        if bad.any():
            for j,a in (np.argwhere(bad)[0],np.unravel_index(np.where(use,gap,-np.inf).argmax(),gap.shape)):
                idx=rows[j]
                cells.append(dict(histories=[int(h[l[idx[0]]]),int(h[r[idx[0]]]),int(h[r[idx[1]]])],
                                  group=int(groups[j]),site=int(i[l[idx[0]]]),action=int(a),
                                  states=t[idx,a].tolist(),tables=p[j,:,a].tolist(),
                                  change=d[j,:,a].tolist(),violation=float(gap[j,a])))
        out[name]=dict(bad_by_group=[int(bad[groups==g].sum()) for g in range(11)],
                       original=int(bad[:,0].sum()),examples=cells)
    print(json.dumps(out))
