"""Independent calibrated local-world sweep. No access to labels or model outputs."""
import numpy as np


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def windows(a):
    x = a.reshape(15, 32, 26, 32).sum(axis=(1,3))
    return x[:-1,:-1] + x[1:,:-1] + x[:-1,1:] + x[1:,1:]


def distances(x, y, z, directions):
    vertical = np.maximum(np.abs(z) - .30, 0)**2
    out = []
    for dx, dy in directions:
        u = np.clip((x*dx + y*dy)/(dx*dx + dy*dy), 0, 1)
        out.append((x-dx*u)**2 + (y-dy*u)**2 + vertical)
    return out


def measure(obs, world, dirs):
    n = len(obs['rgb'])
    k = obs['K_rgb']
    u = (np.arange(832)-k[0,2])/k[0,0]
    v = (np.arange(480)-k[1,2])/k[1,1]
    counts = []
    for slot in range(1, (n-1)//4 - 3):
        block = []
        for f in range(4*slot-3,4*slot+1):
            d = obs['depth_m'][f].astype(np.float64)
            valid = (d>.1) & (d<15)
            pose = world[f]
            xyz = [(a*u + b*v[:,None] + c)*d + t for a,b,c,t in pose[:3]]
            da, left, right = distances(*xyz, dirs)
            hits = valid & (da < .195**2)
            other = valid & (np.minimum(left,right) < .195**2)
            far = valid & (np.minimum(np.minimum(left,right),da) >= .30**2)
            block.append(np.stack([windows(hits & ~other), windows(other), windows(far)]))
        counts.append(np.sum(block,axis=0))
    return np.stack(counts)


def locate(first, second, rgb0, rgb1):
    total = first + second
    n = len(first)
    check(total.shape == (n,3,14,25), 'window layout')
    support = np.where(total[:,1] == 0, total[:,0], 0)
    if not support.max():
        return dict(status='no_target')
    t, i, j = (int(x) for x in np.unravel_index(support.argmax(), support.shape))
    at = [int(x[t,0,i,j]) for x in (first,second)]
    valid = total[t,2] == 2*4*64*64
    y,x = np.indices(valid.shape)
    valid &= (np.abs(y-i) >= 3) | (np.abs(x-j) >= 3)
    result = dict(slot=t+1, target=[i,j], counts=at, controls=np.argwhere(valid).tolist())
    if not valid.any():
        return dict(result, status='no_off')
    change = sum(windows(np.abs(rgb0[f].astype(np.int16)-rgb1[f]).sum(-1))
                 for f in range(4*t+1,4*t+5))
    a,b = np.unravel_index(np.where(valid, change, np.inf).argmin(), valid.shape)
    return dict(result, status='ready', background=[int(a),int(b)],
                background_l1=int(change[a,b]), target_l1=int(change[i,j]))
