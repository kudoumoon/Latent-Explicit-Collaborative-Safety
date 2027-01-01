"""Reconstruct the capacity bound of M65 full from frozen server outputs."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np


def pin(folder, file, expected):
    if sha256((folder/'done.json').read_bytes()).hexdigest() != expected:
        raise ValueError('receipt')
    info = json.loads((folder/'done.json').read_bytes())
    with (folder/file).open('rb') as stream:
        state = sha256()
        for block in iter(lambda: stream.read(1024*1024), b''):
            state.update(block)
    if state.hexdigest() != info['files'][file]:
        raise ValueError('file')


def audit(bank, model):
    pin(bank, 'hy.npy', '91660e0a562ba85c6b99a54eaad654b98ae93cd22c40b55bc3391ca7c1258db3')
    pin(model, 'predictions.npz', 'ed419933ebda88644e0cf64ad8e2931fb07327601afc2ba305c3113de0843d42')
    w = np.load(bank/'hy.npy', mmap_mode='r')
    rows = []
    with np.load(model/'predictions.npz') as z:
        for f in range(4):
            i = np.where(z['fold'] == f)[0]
            r = np.unique(z['full_rate'][i], axis=0)
            if len(r) != 1 or not (r > 0).all():
                raise ValueError('rates')
            b, a = r[0, 0], r[0, 1:]
            mass = w[z['bank_row'][i]].sum(1)
            cap = b+a@np.log1p(mass)
            current = np.logaddexp(0., z['full'][i])
            if not (current <= cap+1.e-10).all():
                raise ValueError('capacity')
            y = z['active_block'][i]
            gaps = [(int(z['ids'][i[j]]), int(k), float(-np.expm1(-cap[j, k])))
                    for j, k in np.argwhere(y & (cap < np.log(2.)))]
            rows.append(dict(fold=f, rates=r[0].tolist(), n=int(y.sum()), gaps=gaps,
                             one=float(-np.expm1(-b-a.sum()*np.log(2.)))))
    return rows


if __name__ == '__main__':
    print(json.dumps(audit(*map(Path, sys.argv[1:])), indent=2))
