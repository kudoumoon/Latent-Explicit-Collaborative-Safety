"""Post-hoc intersection on M27. FIT OWNERS MODEL REPORT."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def load(path,pin):
    if hashlib.sha256((path/'done.json').read_bytes()).hexdigest()!=pin:
        raise ValueError('unverified run')
    meta=json.loads((path/'done.json').read_bytes())
    if hashlib.sha256((path/'cases.npz').read_bytes()).hexdigest()!=meta['files']['cases.npz']:
        raise ValueError('unverified array')
    return np.load(path/'cases.npz')


def main(fit,owners,model,report):
    ref = json.loads((report/'done.json').read_bytes())
    with load(fit,ref['fit']) as f,load(owners,ref['owners']) as o,load(model,ref['model']) as m:
        if not all(np.array_equal(a['ids'],o['ids']) for a in (f,m)):
            raise ValueError('alignment')
        h,k,a,b,_ = np.array(ref['crossed']).T
        i,j = np.searchsorted(o['ids'],h),np.searchsorted(o['ids'],k)
        y = o['y']
        if not (y[i,a] & y[j,b] & ~y[i,b] & ~y[j,a]).all():
            raise ValueError('pair orientation')
        arrays = {arm:f[arm] for arm in f.files if arm.startswith(('active_', 'any_'))}
        for arm in ('hy','geometry'):
            arrays['m23_'+arm+'_risk'] = m[arm+'_risk']
        event = f['group'][i]
        remote = ~o['linked'][i]
        summary = {}
        for arm,s in arrays.items():
            x,z,w,t = s[i,a],s[i,b],s[j,a],s[j,b]
            history = (x>w)&(t>z)
            action = (x>z)&(t>w)
            both = history & action
            if not np.array_equal(both,np.minimum(x,t)>np.maximum(z,w)):
                raise ValueError('four-way order')
            stats = ref['panels']['all']['rows'][arm]['joint']
            if stats['both']!=history.sum() or stats['both_actions']!=action.sum():
                raise ValueError('M27 score mismatch')
            summary[arm] = dict(total=int(both.sum()),remote=int((both & remote).sum()),
                events=np.unique(event[both]).tolist(), accepted=np.flatnonzero(both).tolist(),
                risk=np.stack([x,z,w,t],-1).tolist())
        return dict(summary=summary,rows=ref['crossed'],event=event.tolist(),
                    columns=['i/a danger','i/b legal','j/a legal','j/b danger'],
                    scope='M27 post hoc strict intersection. Zero-based rows. No threshold or clearance.')


if __name__ == '__main__':
    print(json.dumps(main(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
