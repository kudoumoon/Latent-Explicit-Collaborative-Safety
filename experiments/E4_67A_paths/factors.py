"""Factor S includes z0 and both auxiliary channels. Positions never move."""
from itertools import product

import torch


CELLS = tuple(''.join(keys) for keys in product('01', repeat=3))
ORDER = ('native0', 'native1', '000', '111', '010', '101', '001', '110', '100', '011')


def mix(sides, name):
    if name not in CELLS:
        raise ValueError('cell')
    left, right = sides
    for x, y in zip(left, right, strict=True):
        if x.shape != y.shape or x.dtype != y.dtype or x.device != y.device:
            raise ValueError('incompatible sides')
    s, p, r = (sides[int(k)] for k in name)
    if s[0].shape[2] not in (8, 12):
        raise ValueError('unexpected temporal layout')
    z = torch.cat((s[0][:,:,:1], p[0][:,:,1:-4], r[0][:,:,-4:]), dim=2)
    return z, s[1].clone(), s[2].clone()


def changes(x, y):
    same = torch.equal
    return dict(z0=not same(x[0][:,:,:1], y[0][:,:,:1]),
                cond=not same(x[1], y[1]), vision=not same(x[2], y[2]),
                P=not same(x[0][:,:,1:-4], y[0][:,:,1:-4]),
                R=not same(x[0][:,:,-4:], y[0][:,:,-4:]),
                last3=not same(x[0][:,:,-3:], y[0][:,:,-3:]),
                last1=not same(x[0][:,:,-1:], y[0][:,:,-1:]))
