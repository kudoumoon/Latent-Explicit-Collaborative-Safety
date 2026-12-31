"""Read-only post hoc M24 role and source breakdown. OWNERS M23_MODEL."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(folder, pin):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    meta = folder/'done.json'
    if digest(meta)!=pin or digest(folder/'cases.npz')!=json.loads(meta.read_bytes())['files']['cases.npz']:
        raise ValueError('archive drift')
    return np.load(folder/'cases.npz')


def main(owners, model):
    with read(owners,'21a66224681def5910f9a2bfe0397d7feb46261805984b81d244a0d58f57aec2') as o, \
            read(model,'dd01e5d75bc233ec4560b8bb926d195b9e98fc0a4c2985d73cb702e27056c234') as m:
        f,a,y,q,c = [o[k] for k in ('fixed_block','active_block','y','quiet','contact')]
        if not (np.array_equal(m['ids'], o['ids']) and np.array_equal(y, f|a)
                and np.array_equal(q, (m['geometry']==0) & (m['hy']==0))):
            raise ValueError('different panels')
        groups = dict(fixed_only=f&~a, both=f&a, active_only=a&~f, free=~(y|c), contact=c)
        index = np.arange(34)
        sets = dict(all=index>=0, original=index==0, stop=index==1, extensions=index>=2)
        result = {}
        for key,g in groups.items():
            result[key] = {}
            for role,v in sets.items():
                use = g & v
                result[key][role] = dict(n=int(use.sum()), both_quiet=int((q & use).sum()),
                    **{k:int(((m[k]==1) & use).sum()) for k in ('geometry','hy','shifted')})
        result['original_common_misses'] = [
            dict(history=int(o['ids'][h]), first=str(o['first_penetration'][h,0]),
                 interval=o['first_penetration_s'][h,0].tolist())
            for h in np.flatnonzero((q & y)[:,0])]
        result['visibility'] = {k: [int((mask & y).sum()), int((mask & y & q).sum())]
            for k in np.unique(o['visibility']) for mask in [o['visibility']==k]}
        return result


if __name__ == '__main__':
    print(json.dumps(main(*map(Path,sys.argv[1:])),indent=2,sort_keys=True,allow_nan=False))
