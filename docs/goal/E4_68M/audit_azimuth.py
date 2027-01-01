"""M82. Paired contributions, including component deletion. Reads sealed predictions only."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit


def audit(job):
    raw = (job/'done.json').read_bytes()
    metadata = json.loads(raw)
    path = job/'azimuth.npz'
    assert sha256(path.read_bytes()).hexdigest()==metadata['files'][path.name]
    with np.load(path,allow_pickle=False) as f:
        z = {k:f[k] for k in f.files if not k.startswith('p')}
        z['pairs'] = f['pairs']
    ids,comp = z['ids'],z['component']
    h,a,b = z['pairs'].T
    i,j,k = z['history'].T
    assert (z['fold'][i]==z['fold'][j]).all() and (comp[i]==comp[j]).all()
    assert (z['action'][i,k]==z['action'][j,k]).all()
    case = z['active_block']
    quiet = ~z['baseline'] & ~z['reference']
    legal = ~z['y']
    assert (case[h,a]&legal[h,b]).all() and (case[i,k]&legal[j,k]).all()
    assert len(ids)==162 and case.sum()==253 and (case&quiet).sum()==9
    details = {}
    for held in range(3):
        test = z[f'test_{held}']
        use = z[f'use_{held}']
        if held<2:
            assert not (test&use).any()
        assert not use[:,0].any()
        for fold in range(4):
            selected = use & (z['fold'][:,None]!=fold)
            info = metadata['fits'][held*4+fold]
            assert info['count']==selected.sum() and info['positive']==case[selected].sum()
        def item(key):
            return z[f's{held}_'+key]
        on = item('joint')
        direction = item('dir')
        assert abs(on-item('off')-direction).max()<1.e-12 and (direction[:,1]==0.).all()
        stats = {}
        idx = test[h,a] & test[h,b]
        use_hist = test[i,k] & z['exact']
        def compare(s):
            out = {}
            for key,value,group,mask in [
                ('action',(on[h,a]>on[h,b]).astype(int)-(s[h,a]>s[h,b]),comp[h],idx),
                ('history',(on[i,k]>on[j,k]).astype(int)-(s[i,k]>s[j,k]),comp[i],use_hist),
                ('brier',((expit(s)-case)**2-(expit(on)-case)**2).ravel(),
                 np.repeat(comp,34),test.ravel())]:
                rows = []
                for c in np.unique(group[mask]):
                    diff = value[mask & (group==c)]
                    rows.append([int(c),len(diff),float(diff.sum())])
                out[key] = rows
            return out
        for key in ('off','geometry','mean','roll','radial','rgbd'):
            stats[key] = compare(item(key))
        def changes(key):
            v = item(key)
            return [[int(ids[r]),int(t),int(case[r,t]),int(z['fixed_block'][r,t]),
                     int(z['contact'][r,t]),float(v[r,t]),float(on[r,t]),bool(quiet[r,t])]
                    for r,t in zip(*np.where(test & ((v>=0.)!=(on>=0.))))]
        signals = [[int(ids[r]),int(t),float(item('geometry')[r,t]),float(item('off')[r,t]),
                    float(on[r,t])] for r,t in zip(*np.where(test & quiet & case))]
        details[held] = dict(components=stats,changes=changes('off'),quiet=signals)
    print(json.dumps(dict(source=sha256(raw).hexdigest(),details=details),indent=1))


if __name__=='__main__':
    audit(Path(sys.argv[1]))
