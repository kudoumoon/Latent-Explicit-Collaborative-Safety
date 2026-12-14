"""CPU check of GPU exploratory length proposals. Offline ranking uses geometry.
A diagnostic deliberately selecting possible errors, never a frequency estimate.
"""
from pathlib import Path
import csv
import json
import sys
import hashlib

import numpy as np
from cross import CrossRoom, layout
from wms.evidence import GRID
from wms.sweep import state

run = Path(sys.argv[1])
meta = json.loads((run/'job.json').read_text())
assert meta['status']=='matched'
out = run/'cpu_check'
out.mkdir()
support = np.flatnonzero(np.linalg.norm(GRID,axis=1)<1.51)


def gap(p,d,lengths):
    proj = np.clip(d@p.T,0,lengths[:,None])
    return np.sqrt(((p[None,:,:]-proj[:,:,None]*d[:,None,:])**2).sum(2).min(1))-.25


def offline_rank(scene, bits, d, lengths):
    # Sample at 2 mm or finer for ranking only. Use PyBullet separately below.
    candidates = np.full(len(d), 10.)
    for j,bit in enumerate(bits):
        if bit!='1':
            continue
        ax = 'xy'[j]
        center = np.array([scene['d'+ax]+.06, scene['c'+ax]])
        for s in range(0,len(d),128):
            sl = slice(s,s+128)
            end = (d[sl]*lengths[sl,None])[:, [j,1-j]]
            diff = abs(end[:,None,:]*np.linspace(0,1,626)[None,:,None]-center)-[.06,.40]
            dist = np.linalg.norm(np.maximum(diff,0),axis=2).min(1)-.25
            candidates[sl] = np.minimum(candidates[sl],dist)
    return candidates


rows = []
for key,h in meta['hashes'].items():
    seed,bits,policy = key.split('_')
    f = Path(meta['root'])/'raw'/f'{seed}_{bits}'/(policy+'.npz')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h
    with np.load(f) as m, np.load(run/(key+'.npz')) as proposed:
        missing = GRID[np.setdiff1d(support,m['free'])]
        xy = m['xy']
        d = proposed['direction']
        length = proposed['cuda']
    def batch(p):
        if not len(p):
            return np.full(len(d),np.inf)
        return np.concatenate([gap(p,d[i:i+128],length[i:i+128]) for i in range(0,len(d),128)])
    hit,free = batch(xy),batch(missing)
    allow = (hit>=-.001)&(free>np.sqrt(.25**2+1e-12)-.25)&(length>0)
    scene = layout(int(seed))
    rank = offline_rank(scene,bits,d,length)
    np.savez(out/(key+'.npz'),gap=hit,missing_clearance=free,passed=allow,offline_rank=rank)
    assert allow.any()
    i = int(np.argmin(np.where(allow,rank,np.inf)))
    room = CrossRoom(scene,bits)
    try:
        ts = np.linspace(0,length[i],int(np.ceil(length[i]/.00025))+1)
        g = np.array([room.gap(*(u*d[i])) for u in ts])
        np.save(out/(key+'.npy'),g)
    finally:
        room.close()
    rows.append(dict(key=key,proposed=len(d),positive_count=int((length>0).sum()),confirmed=int(allow.sum()),
                     index=i,degrees=i*.05,length=length[i],x=d[i,0]*length[i],y=d[i,1]*length[i],
                     observed=hit[i],min_missing_clearance=free[i],decision='PASS',
                     offline_rank=rank[i],reference_gap=g.min(),reference=state(g.min()),
                     stable=state(g.min())==state(g.min()-.000125)))
with (out/'selected.csv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
for row in rows:
    print(row['key'],row['confirmed'],row['index'],row['observed'],row['reference_gap'],row['reference'])
