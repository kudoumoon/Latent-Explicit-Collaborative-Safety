"""Read-only post hoc source check. Supply MODEL FIT DATA CLOCK (M22, M18, M3/data, M7)."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def checked(folder, expected, name):
    raw = (folder/'done.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('receipt mismatch')
    meta = json.loads(raw)
    pin = meta['public'] if name == 'public.npz' else meta['files'][name]
    with (folder/name).open('rb') as stream:
        code = hashlib.sha256()
        while piece := stream.read(8 << 20):
            code.update(piece)
    if code.hexdigest() != pin:
        raise ValueError('file mismatch')
    return np.load(folder/name)


def audit(model, fit, public, truth):
    rows = model['records']
    sites, first = np.unique(rows[rows[:, 0] < 39][:, [0, 2]], axis=0, return_index=True)
    first = np.flatnonzero(rows[:, 0] < 39)[first]
    hist, cell = sites.T
    active = truth['mask'][hist, cell]
    h, c = hist[active], cell[active]
    data = dict(f3_sites=len(sites), material=len(h), selected=sites[active].tolist())
    k = public['k'][h].astype(float)
    z = public['z'][h].astype(float)
    offsets = fit['hy_6801_delta'][h, :, cell].astype(float)
    ix = np.arange(len(h))

    def back(v, u, t):
        uv = np.stack([12*u+6, 12*v+6, np.ones(len(v))], -1)
        return np.linalg.solve(k, uv[..., None])[..., 0]*z[ix, t, v, u, None]

    now = back(*np.divmod(c, 52), 48)
    for j, t in enumerate((24, 36)):
        target = truth['past'][h, j, c]
        predicted = now+offsets[:, j]
        p = np.einsum('bij,bj->bi', k, predicted)
        xy = (p[:, :2]/p[:, 2:]-6.)/12.
        if np.abs(xy-np.rint(xy)).min() < 1.e-10:
            raise ValueError('ambiguous endpoint')
        x, y = np.floor(xy).astype(int).T
        endpoints = np.stack([back(y+b//2, x+b%2, t) for b in range(4)], 1)
        distances = np.linalg.norm(endpoints-target[:, None], axis=-1)*1000
        report = dict(original_mm=(np.linalg.norm(predicted-target, axis=-1)*1000).tolist(),
                      alternatives_mm=distances.tolist())
        for method in ('hy', 'geometry', 'shifted'):
            code = model['index_'+method][first[active]]
            address = code%4 if t == 24 else code//4
            report[method] = distances[ix, address].tolist()
        data[str(t)] = report
    return data


if __name__ == '__main__':
    names = ['cases.npz', 'cases.npz', 'public.npz', 'material.npz']
    pins = ['69518137b8379ffdf5e0f352b0f1f8381faef50903253880d7766e3c31b41285',
            '8226ef753a8de75a442bdc932466c67faa510b2ba6f788d87140085489ce7037',
            '344195ac317ed5209e3b100030a339b5828d47a7de1e9019ee0c0f4f67910249',
            '22dc0feef9d6538a827186aeaa16c2253d520b47f7477882640a7eb5d0fa4041']
    print(json.dumps(audit(*(checked(Path(p), code, name) for p, code, name in
                             zip(sys.argv[1:], pins, names, strict=True)))))
