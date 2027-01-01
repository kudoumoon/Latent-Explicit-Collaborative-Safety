"""M81 independent reconstruction from the sealed array. Run with python -B."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def main(job):
    raw = (job/'done.json').read_bytes()
    report = json.loads(raw)
    file = job/'envelope.npz'
    assert report['files'][file.name] == sha256(file.read_bytes()).hexdigest()
    result = dict(source=sha256(raw).hexdigest())
    with np.load(file, allow_pickle=False) as data:
        z = {key:data[key] for key in data}
    a, gap = z['action'], z['gap']
    assert gap.shape == (162,34,2) and np.all(gap[:,:,0]<=gap[:,:,1])
    bearings = np.degrees(np.arctan2(a[:,:,0],a[:,:,2]))%360
    sector = ((bearings+22.5)//45).astype(int)%8
    sector[:,1] = -1
    # In the original run 'sector' stores bounds. Rebuild labels independently.
    assert z['sector'].shape == (162,34,2)
    for k in range(8):
        label = report['report']['sector']['sector'+str(k)]['all']
        assert np.array_equal(np.bincount(z['truth'][sector==k],minlength=4),[c[0] for c in label])
    for mode in ['point','sector']:
        strict = []
        for j in range(34):
            d = np.linalg.norm(a-a[:,j:j+1],axis=2)
            assert np.all(gap[:,j:j+1,0]<=gap[:,:,1]+d+1.e-10)
            mask = (d>1.e-6) & (np.linalg.norm(a-a[:,:1],axis=2)>1.e-6)
            if mode=='sector' and j!=1:
                arc = abs(bearings-45*sector[:,j:j+1])
                mask &= (np.minimum(arc,360-arc)>23.5) | (sector==-1)
            assert np.array_equal(mask,z[mode+'_mask'][:,j])
            low = np.where(mask,gap[:,:,0]-d,-np.inf)
            high = np.where(mask,gap[:,:,1]+d,np.inf)
            idx = np.array([low.argmax(1),high.argmin(1),np.where(mask,d,np.inf).argmin(1)]).T
            assert np.array_equal(idx,z[mode+'_index'][:,j])
            ii = np.arange(len(a))
            for key, (l,r) in [(mode,(0,1)),(mode+'_near',(2,2))]:
                b = np.array([low[ii,idx[:,l]],high[ii,idx[:,r]]]).T
                assert np.array_equal(b,z[key][:,j])
                assert np.all((b[:,0]<=gap[:,j,1]+1.e-10)&(b[:,1]>=gap[:,j,0]-1.e-10))
            strict.append((z[mode][:,j,0]<-.001)&(z[mode][:,j,1]>.001))
        penetration = gap[:,:,1]<-.001
        both = np.asarray(strict).T & penetration
        new = (z[mode][:,:,1]<-.001) & (z[mode+'_near'][:,:,1]>=-.001)
        missed = penetration & z['quiet']
        def example(i,j):
            return dict(key=[int(z['ids'][i]),int(j)],gap=gap[i,j].tolist(),
                        bounds=z[mode][i,j].tolist(),nearest=z[mode+'_near'][i,j].tolist(),
                        indices=z[mode+'_index'][i,j].tolist())
        result[mode] = dict(rechecked=int(penetration.size),both=int(both.sum()),
                            both_missed=int((missed&both).sum()),extra=int(new.sum()),
                            first=example(*np.argwhere(new)[0]) if new.any() else None,
                            original=example(np.flatnonzero(z['ids']==10)[0],0))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
