"""C35b. Buy extra columns using the mass outside the common strip."""
from pathlib import Path
import io
import json
import sys

import numpy as np

from . import strips
from .window import require, checked, write


def position(knots,tick):
    require(1<=tick<=17, 'camera window')
    ticks = [0,6,12,24]
    j = int(np.searchsorted(ticks,tick))
    a = (tick-ticks[j-1])/(ticks[j]-ticks[j-1])
    return (1-a)*knots[j-1]+a*knots[j]


def raster(x,k,relative,mass):
    cam = (x@relative[:3,:3].T+relative[:3,3])@k.T
    front = cam[:,2]>0
    u,v = (cam[front,:2]/cam[front,2:]).T
    inside = (u>=0)&(u<624)&(v>=0)&(v<360)
    pixel = np.rint(u[inside]).astype(int)
    # Convolution with the footprint of a 12-pixel-wide centre.
    bins = np.bincount(pixel,weights=mass[front][inside],minlength=625)
    return np.convolve(bins,np.ones(12)/12)[6:630]


def select(core,score):
    require(len(set(core))==32 and score.shape==(624,) and
            np.isfinite(score).all() and (score>=0).all(),'allocation')
    cols = core.copy()
    distance = abs(np.arange(624)[:,None]-core).min(1)
    score = score.copy()
    score[cols] = -1.
    for _ in range(32):
        best = np.flatnonzero(score==score.max())
        pick = int(best[np.argmax(distance[best])])
        score[pick] = -1.
        distance = np.minimum(distance,abs(np.arange(624)-pick))
        cols.append(pick)
    return cols


def policy(data):
    def lookup(fold,t,k,relative,core):
        plans = {}
        for arm in ('geometry','hy','shifted'):
            scores = np.zeros((3,624))
            for seed in (6801,6802,6803):
                key = f'{fold}_{seed}_{arm}'
                trail = data[key]
                mass, vote = data[key+'_mass']
                x = position(trail,t)
                scores[0] += raster(x,k,relative,mass*vote)
                scores[1] += raster(x,k,relative,mass)
                scores[2] += raster(trail[0],k,relative,mass*vote)
            for suffix,s in zip(('','_novote','_static'),scores,strict=True):
                plans['multi_'+arm+suffix] = select(core,s)
        return plans
    return lookup


def run(out,root,bank,parent,digest):
    index = json.loads(checked((parent/'trails.json').read_bytes(),digest))

    def fetch(i):
        with np.load(io.BytesIO(checked((parent/f'trails{i}.npz').read_bytes(),
                                       index['files'][str(i)]))) as data:
            return policy(dict(data))

    strips.run(out,root,bank,fetch)
    results = {}
    for fold,rows in json.loads((out/'ledger.json').read_bytes()).items():
        comparisons = {}
        for a,b in [('hy','geometry'),('hy','shifted'),('hy','hy_novote'),
                    ('hy','hy_static'),('geometry','geometry_novote')]:
            pairs = [(r['detail']['multi_'+a],r['detail']['multi_'+b]) for r in rows]
            comparisons[a+'_vs_'+b] = dict(changed=sum(strips.changed(x,y) for x,y in pairs),
                ticks=sum(set(m)!=set(n) for x,y in pairs
                          for m,n in zip(x['columns'],y['columns'],strict=True)),
                gained=sum(bool(x['timely'] and not y['timely']) for x,y in pairs),
                lost=sum(bool(y['timely'] and not x['timely']) for x,y in pairs))
        results[fold] = comparisons
    write(out/'changes.json',results)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:5]),sys.argv[5])
