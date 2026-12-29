"""F3 train, incremental identifiability using C20's existing observable definitions."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from check_f3 import PIN, keyed, read, require
from experiments.E4_67C20_data.contrast import indicators, summarize
from experiments.E4_67C20_data.observe import depth_delta


def visible(x, y):
    return {k:int(v[0]>0) for k,v in depth_delta(x[None], y[None]).items()}


def main(pack):
    require(hashlib.sha256((pack/'SHA256SUMS').read_bytes()).hexdigest()==PIN,'source')
    groups = []
    counts = defaultdict(Counter)
    for d in sorted(pack.glob('Sample_*')):
        route = read(d/'metadata/lineage.json')['histories']
        require(len(route)==3 and all(h['split']=='train' and h['family']=='F3' for h in route),'scope')
        req = keyed(read(d/'actions/request.json')['requests'],'history_key')
        refs = keyed(read(d/'scoring/physical_truth.json')['rows'],'candidate_key')
        actions = np.load(d/'actions/candidates.npy',allow_pickle=False)
        y, z = [], []
        for record in route:
            folder = (d/record['observation_path']).resolve()
            require(folder.parent==(d/'observations').resolve(),'route')
            pose = np.asarray(read(folder/'calibration.json')['camera_cv'])
            require(np.allclose(pose[36:],pose[48],atol=2.e-5,rtol=0), 'camera change')
            z.append(np.load(folder/'depth/frames.npy',mmap_mode='r',allow_pickle=False))
            rows = keyed(req[record['history_key']]['candidates'],'dispatch_idx')
            y.append([refs[rows[j]['candidate_key']]['labels']['lecs'] for j in range(34)])
        groups.append((route[0]['cluster_key'],indicators(actions,y)))
        for frame in (36,42,47):
            for i in range(3):
                own = visible(z[i][frame],z[i][48])
                counts['own_'+str(frame)].update(own)
                counts['own_'+str(frame)]['n'] += 1
            for i,j in combinations(range(3),2):
                cross = visible(z[i][frame],z[j][frame])
                own_i = visible(z[i][frame],z[i][48])
                own_j = visible(z[j][frame],z[j][48])
                flips = sum((a=='BLOCK')!=(b=='BLOCK') for a,b in zip(y[i],y[j],strict=True))
                counts['pairs_'+str(frame)]['n'] += flips
                for k,v in cross.items():
                    counts['pairs_'+str(frame)]['between_'+k] += flips*v
                    counts['pairs_'+str(frame)]['different_flag_'+k] += flips*(own_i[k]!=own_j[k])
                    counts['pairs_'+str(frame)]['both_changed_'+k] += flips*own_i[k]*own_j[k]
    require(len(groups)==13 and counts['pairs_47']['n']==90,'scope')
    print(json.dumps(dict(pin=PIN,movements=summarize(groups),depth=counts),sort_keys=True,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
