"""A necessary input-equality audit. Never constructs model requests or transfers scores."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import runpy
import sys

import numpy as np

from .core import require
from .static import pinned


def sample(rgb):
    require(rgb.shape == (360,624,3) and rgb.dtype == np.uint8, 'calibrated RGB domain')
    return hashlib.sha256(rgb[6::12,6::12].tobytes()).digest()


def main(root, jobs, out, prep):
    pinned(root/'bench.py','ceb19c363fd2b7a087733aeea1e330728013fd5dda9659ec9c2722f60582040a')
    pinned(root/'index.csv','1ee9ae2a924a29c997b978701dd2e082dda2275a34511c5c163e49dfc905e75d')
    pinned(root/'SHA256SUMS','b97b75374193344deef9cb6e13e2f077dbfdde078d7ab2886ed138959cf59380')
    bench = runpy.run_path(str(root/'bench.py'))
    old = Path((jobs/'m68expand1/run').read_text().strip())
    require((old/'exit').read_text().strip() == '0', 'old status')
    info = json.loads(pinned(old/'data/done.json','344195ac317ed5209e3b100030a339b5828d47a7de1e9019ee0c0f4f67910249'))
    public = old/'data/public.npz'
    pinned(public,info['public'])
    with np.load(public) as f:
        grid = f['rgb']
    require(grid.shape == (195,49,30,52,3) and grid.dtype==np.uint8, 'M train roster')
    frames = (48,0,24,36,42)
    banks = {i:[hashlib.sha256(v.tobytes()).digest() for v in grid[:,i]] for i in frames}
    roster = json.loads(pinned(old/'data/sensors/index.json',info['index']))
    profiles, evidence = {}, []
    n = 0
    for name,expected in [('core',20),('c20',28),('paired',48),('continuous',12),('round4',112)]:
        count = Counter()
        groups = defaultdict(set)
        for uid,b,h,_,_ in bench['outcomes'](name).values():
            groups[uid].add((b,h))
        for row in bench['select'](protocol=name):
            if name!='core' and '待复签' not in row['status']:
                continue
            uid = row['id']
            if name=='core':
                keys = [(0,0),(0,1)]
            else:
                keys = sorted(groups[uid])
            count['groups'] += 1
            for branch,h in keys:
                count['histories'] += 1
                candidates = list(range(len(grid)))
                history = bench['read_request'](uid,h)['rgb'] if name=='core' else None
                for i in frames:
                    img = history[i] if history is not None else bench['read_rgbd'](uid,i,h,branch)[0]
                    require(img.dtype==np.uint8 and img.ndim==3 and img.shape[2]==3,'image domain')
                    if i == 48:
                        count[str(img.shape[1])+'x'+str(img.shape[0])] += 1
                    if img.shape != (360,624,3):
                        candidates = []
                        count['different_resolution'] += 1
                        break
                    key = sample(img)
                    candidates = [j for j in candidates if banks[i][j]==key]
                    count['through_'+str(i)] += int(bool(candidates))
                    if not candidates:
                        break
                full = []
                if name == 'core':
                    with np.load(prep/'sensors'/f'{n:03}.npz') as new:
                        require(np.array_equal(new['rgb'],history), 'core roster')
                        for j in candidates:
                            path = old/'data/sensors'/f'{j:03}.npz'
                            pinned(path,roster[f'{j:03}'])
                            with np.load(path) as src:
                                same = {k:bool(np.array_equal(src[k],new[k])) for k in new.files}
                                count['rgb49'] += int(same['rgb'])
                                if all(same.values()):
                                    full.append(j)
                    count['exact_sensor'] += int(bool(full))
                    n += 1
                evidence.append([uid,branch,h,i,candidates,full])
        require(count['histories']==expected,'dispatch '+name)
        profiles[name]=dict(count)
        print(name,count,flush=True)
    for name, item in [('cache',profiles),('private',evidence)]:
        with (out/(name+'.json')).open('x') as f:
            json.dump(item,f,indent=2,sort_keys=True)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
