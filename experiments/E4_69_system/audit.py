"""C1 read-only attribution after scoring. No label access in the predictor."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from .core import require
from .score import METHODS


def projection(k, pose, z, expected):
    """Independently check the z buffer and measure cell snapping and inversion."""
    y, x = np.indices((30,52)).reshape(2,-1)*12+6
    uv = np.stack([x,y,np.ones_like(x)], -1)
    rays = uv @ np.linalg.inv(k).T
    errors = []
    for i in range(24,49):
        q = rays*z[i].reshape(-1,1) @ pose[i,:3,:3].T
        front = np.flatnonzero(q[:,2] > 0)
        im = q[front] @ k.T
        xy = im[:,:2]/im[:,2:]
        ok = ((xy >= 0)&(xy < [624,360])).all(1)
        a,b = (xy[ok]//12).astype(int).T
        ids = b*52+a
        keep, order = np.unique(ids[np.argsort(im[ok,2])], return_index=True)
        src = front[ok][np.argsort(im[ok,2])[order]]
        check = np.zeros(1560)
        check[keep] = q[src,2]
        require(np.allclose(expected[i].ravel(), check, atol=1e-6, rtol=1e-6), 'z-buffer')
        if not len(src):
            errors.append([i,0,len(ids),None,None,None])
            continue
        exact = q[src] @ k.T
        err = np.linalg.norm(exact[:,:2]/exact[:,2:]-uv[keep,:2], axis=1)
        approx = (rays[keep]*q[src,2:]) @ np.linalg.inv(pose[i,:3,:3]).T @ k.T
        back = np.linalg.norm(approx[:,:2]/approx[:,2:]-uv[src,:2], axis=1)
        errors.append([i,len(src),len(ids)-len(src),float(err.mean()),float(err.max()),float(back.max())])
    return errors


def paired(rows):
    common = [r for r in rows if all(r[m] is not None for m in METHODS)]
    require(len(common)==32, 'joint budget')
    out = {}
    for k in METHODS:
        a = np.array([r[k] >= .5 for r in common])
        y = np.array([r['truth']=='BLOCK' for r in common])
        m = np.array([r['geometry'] >= .5 for r in common])
        right = (a==y).reshape(-1,2,2)
        out[k] = dict(action_pairs=int(right.all(2).sum()), history_pairs=int(right.all(1).sum()),
                      geometry_only_block=int((m & ~a & y).sum()), other_only_block=int((a & ~m & y).sum()),
                      geometry_only_free=int((m & ~a & ~y).sum()), other_only_free=int((a & ~m & ~y).sum()))
    return out


def main(prev, score, out):
    folds = json.loads((score/'cases.json').read_bytes())
    counts = Counter()
    registration, detail = [], []
    for group in range(10):
        group_inputs = []
        for i in (4*group,4*group+2):
            with np.load(prev/'requests'/f'{i:03}.npz') as f:
                r = dict(f)
            with np.load(prev/'sensors'/f'{i//2:03}.npz') as f:
                rgb = f['rgb']
            depth = np.load(prev/'manager'/f'{i//2:03}.npy', mmap_mode='r')
            native = depth[:,6::12,6::12]
            group_inputs.append(dict(depth=depth, rgb=rgb, pose=r['pose'], native=native,
                                     z=r['z'], k=r['k'], basis=r['basis'], action=r['action']))
            stats = projection(r['k'],r['pose'],native,r['z'])
            if np.max(abs(r['pose'][24:]-np.eye(4)))>1e-8:
                registration.append(stats)
        u,v = group_inputs
        same = {key:np.array_equal(u[key],v[key]) for key in u}
        for key in ('native','z','depth','rgb'):
            same[key+'_late'] = np.array_equal(u[key][24:],v[key][24:])
        for j in (0,1):
            with np.load(prev/'requests'/f'{4*group+j:03}.npz') as a, np.load(
                    prev/'requests'/f'{4*group+j+2:03}.npz') as b:
                require(np.array_equal(a['action'],b['action']), 'camera action')
        require(same['basis'] and same['k'], 'inconsistent camera')
        for key, val in same.items():
            counts[key] += int(val)
        if same['z_late']:
            for rows in folds:
                for j in (0,1):
                    for k in METHODS:
                        require(rows[4*group+j][k] == rows[4*group+j+2][k], 'input equality')
        detail.append(same)
    samples = np.array([r for seq in registration for r in seq if r[1]],float)
    counts['same_late_after_projection_only'] = sum(r['z_late'] and not r['native_late'] for r in detail)
    counts['same_late_after_sampling_only'] = sum(r['native_late'] and not r['depth_late'] for r in detail)
    agg = dict(same=dict(counts), paired=[paired(rows) for rows in folds],
               registration=dict(frames=len(registration)*25, empty=len(registration)*25-len(samples),
                                 occupied=int(samples[:,1].sum()), duplicates=int(samples[:,2].sum()),
                                 mean_px=float(np.average(samples[:,3],weights=samples[:,1])),
                                 max_px=float(samples[:,4].max()), max_back_px=float(samples[:,5].max())))
    for name,obj in [('audit',agg),('private',dict(registration=registration, detail=detail))]:
        with (out/(name+'.json')).open('x') as f:
            json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
    print('paired review complete')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
