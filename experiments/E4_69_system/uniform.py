"""C14 fixed-cost uniform time control. Reuse sealed C13 sensor projections."""
from pathlib import Path
import json
import sys

import joblib
import numpy as np

from .time_pair import train, require, FRAMES

MODES = ('uniform_single','uniform_pair')
UNIFORM = np.arange(0,49,6)


def work(path,out):
    with np.load(path) as d:
        x,q,y = d['x'],d['q'],d['y']
    require(x.shape[2:]==q.shape[1:]==(9,13,2),'nine only')
    scores = {}
    for key in MODES:
        model,s = train(x.reshape(len(x),2,-1)/3,y,q.reshape(len(q),-1)/3,key.endswith('pair'))
        scores[key] = s
        joblib.dump(model,out/(key+'.joblib'))
    with (out/'scores.npz').open('xb') as f:
        np.savez(f,**scores)


def alias(data, cells, inputs):
    idx = tuple(cells.transpose(2,0,1))
    p = inputs[idx]
    u,v = cells[:,0,0],cells[:,2,0]
    z = data['z']
    for name in ('k','pose','times','clock'):
        require(np.array_equal(data[name][u],data[name][v]), 'unequal calibration '+name)
    paths = data['path'][idx]
    require(np.array_equal(paths[:,:2],paths[:,2:]),'different motion')
    report = {}
    for key,frames in [('late',FRAMES),('uniform',UNIFORM),('full',np.arange(49))]:
        same = (p[:,:2,frames]==p[:,2:,frames]).all((2,3,4))
        raw = (z[u][:,frames]==z[v][:,frames]).all((1,2,3))
        require(not (raw & ~same.all(1)).any(), 'identical input produced different representation')
        report[key] = dict(groups=len(u),same_z=int(raw.sum()),same_both=int(same.all(1).sum()),
                           same_actions=int(same.sum()),extra=int((~raw & same.all(1)).sum()))
    return report


def launch(out, raw, prior):
    from .residential import archive,worker
    from .natural_score import run
    base = archive(prior/'cases.npz',
                   'f9c7ff877c9175c1abd9840e45775a34fa6cb038bdd8487d03e02dc179ea9d4b')
    pins = ['006d5b6099830577da7c29c1047287a6e79d89bf672dd193dc84829bd3a961a4',
            '5ca2a87cc1ea8dad4cd7fe2215280617767389e8c25fd4c0c50faf7db329224f']
    keys, cells = base['fold'],base['cells']
    scores = {n:np.full(base['y'].size,np.nan) for n in MODES}
    inputs = np.full((len(keys)*2,49,13,2),np.nan)
    rng = np.random.default_rng(6909)
    for j in range(2):
        folder = out/f'fold{j}'
        (folder/'model').mkdir(parents=True)
        x = archive(prior/f'fold{j}/data.npz',pins[j])
        tr = rng.permutation(np.flatnonzero(keys!=j))
        ii = rng.permutation(np.flatnonzero(np.repeat(keys==j,2)))
        require(np.array_equal(base['y'][tr],x['y']), 'training order')
        inputs[ii] = x['q']
        with (folder/'data.npz').open('xb') as f:
            np.savez(f,x=x['x'][:,:,UNIFORM],q=x['q'][:,UNIFORM],y=x['y'])
        worker(folder, 'reader.uniform')
        with np.load(folder/'model/scores.npz') as s:
            for name in MODES:
                scores[name][ii] = s[name]
    require(np.isfinite(inputs).all(),'missing')
    with (out/'sealed.npz').open('xb') as f:
        np.savez(f,fold=keys,**{k:v.reshape(-1,2) for k,v in scores.items()})
    run(out,raw,out,MODES)
    with np.load(raw/'samples.npz') as data:
        x = dict(data)
    audits = {label:alias(x,cells[keys[cells[:,0,0]]==j],inputs.reshape(-1,2,49,13,2))
              for j,label in enumerate(('primary','reverse'))}
    with (out/'alias.json').open('x') as f:
        json.dump(audits,f,indent=2)


if __name__ == '__main__':
    if sys.argv[1]=='/data.npz':
        work(*map(Path,sys.argv[1:]))
    else:
        launch(*map(Path,sys.argv[1:]))
