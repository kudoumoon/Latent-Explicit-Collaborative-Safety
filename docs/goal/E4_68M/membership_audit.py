"""Read-only M18b audit. Supply sealed m68armcheck1 and m68transfer1 directories."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def checked(folder, edition):
    p = Path(folder)/'cases.npz'
    with p.open('rb') as f:
        h = sha256()
        while row := f.read(8 << 20):
            h.update(row)
    if h.hexdigest() != edition:
        raise ValueError('case edition mismatch')
    return np.load(p, allow_pickle=False)


def audit(z, frozen):
    ids = z['index']
    active = z['active']
    valid = frozen['valid_site'][ids]
    group = z['group']
    fixed = z['fixed_status']
    if not all((fixed[group == g] == fixed[group == g][0]).all() for g in np.unique(group)):
        raise ValueError('unstable fixed truth')
    y = z['status'] == 'BLOCK'
    if not np.array_equal(y, (fixed == 'BLOCK') | (z['active_status'] == 'BLOCK')):
        raise ValueError('inconsistent source truth')
    result = dict(members=int(active.sum()), invalid=int((active & ~valid).sum()))
    for arm in ('geometry', 'hy', 'shifted'):
        p = {k: z[arm+'_'+k] for k in ('l', 'r', 'sl', 'sr', 'f')}
        face = frozen[arm+'__available'][ids]
        flags = frozen[arm+'_pair'][ids]
        def read(member, other):
            u = np.maximum(p['l'][member], p['r'][other]).astype(float).mean(-2)
            f = p['f'][other]
            return (f+(1.-f)*u >= .5) | p['sl'][member] | p['sr'][other]
        out = {}
        for label in ('BD', 'AB'):
            h = np.array([[np.flatnonzero((z['arm'] == k) & (group == g)).item()
                           for k in label] for g in np.unique(group)])
            alarm = read(h, h)
            if not np.array_equal(alarm, flags[h]):
                raise ValueError('independent alert replay')
            swapped = read(h[:, ::-1], h)
            target = y[h]
            split = target[:, 0] != target[:, 1]
            correct = alarm == target
            stable = ~split[:, None]
            changed = swapped != alarm
            pos = split & correct.all(1)
            count = face[h].sum(1)[:, None]
            out[label] = dict(flips=int(split.sum()), both=int(pos.sum()),
                              reverse=int((pos & changed.all(1)).sum()),
                              donor=int((swapped == alarm[:, ::-1]).sum()),
                              ends=int(alarm.size), changed=int(changed.sum()),
                              stable_right=int((stable & correct).sum()),
                              broken=int((stable & correct & changed).sum()),
                              repaired=int((stable & ~correct & changed).sum()),
                              surfaces=[[int((pos & (count == n)).sum()),
                                         int((split & (count == n)).sum())] for n in range(3)])
        result[arm] = out
    return result


if __name__ == '__main__':
    with checked(sys.argv[1], 'acfb5269600b0ebe564e9f535ead0b843ad4a6266ce0b22b982436c685173794') as a, \
            checked(sys.argv[2], 'df70abbb666ac00688136a873c530a83afbac19fd6a65f630751d714e0ce1a4f') as b:
        print(json.dumps(audit(a, b), indent=2))
