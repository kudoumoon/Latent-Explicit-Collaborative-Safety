"""Expose candidate features and, separately, same-prefix diagnostics for audit."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C5_value.geometry import INPUT, check, sha
from experiments.E4_67C4_safety.change import B
from experiments.E4_67C5_value.panel import EVENTS


def tensor(p, pin, shape):
    check(sha(p) == pin, 'raw archive')
    x = torch.load(p, map_location='cpu', weights_only=True)
    check(tuple(x.shape) == shape and x.dtype == torch.bfloat16 and torch.isfinite(x).all(),
          'activation')
    return x


def pool(h):
    return h.double().reshape(len(h), 15, 2, 26, 2, -1).mean((2, 4)).reshape(len(h), 390, -1).numpy()


def norm(x):
    return np.linalg.norm(x, axis=-1)


def differences(early, a, b, proj):
    def views(v):
        return np.stack([norm(v), norm(v @ proj)], axis=1)
    return dict(within=views(b-a), update=views(a-early), direct=views(b-early))


def main(out, geo, gpu, model):
    torch.set_num_threads(2)
    ix = json.loads((geo/'index.json').read_bytes())
    check(sha(geo/'features.json') == ix['features'] and sha(model/'fitted.npz') == B, 'inputs')
    data = json.loads((geo/'features.json').read_bytes())
    info = json.loads((gpu/'index.json').read_bytes())
    check(info['source'] == INPUT and len(info['records']) == len(data) == 168, 'frames')
    with np.load(model/'fitted.npz') as b:
        proj = b['joint__H']/b['H_scale']
    prepared, audit = [], []
    for i, (record, row) in enumerate(zip(info['records'], data, strict=True)):
        g, step = divmod(i, 7)
        if step == 0:
            pref = tensor(gpu/f'prefix{g:03d}.pt', record['prefix'], (2, 30, 52, 2048))
            early = pool(pref)[1]
            addr = row['loc']
        check(row['loc'] == addr and record['prefix'] == info['records'][g*7]['prefix'], 'address')
        h = tensor(gpu/f'{i:03d}.pt', record['file'], (4, 30, 52, 2048))
        z = tensor(gpu/f'z{i:03d}.pt', record['zfile'], (1, 32, 4, 30, 52))
        a, b = pool(h[1:3])
        latent = z[0].permute(1, 2, 3, 0).double().reshape(4, 15, 2, 2, 26, 2, 2, 32)
        latent = latent.mean((2, 3, 5, 6)).reshape(4, 390, 32).numpy()
        values = differences(early[addr], a[addr], b[addr], proj)
        values['vae'] = norm(latent[2, addr]-latent[1, addr])[:, None]
        prepared.append({k: v.tolist() for k, v in values.items()})
        if step == 0:
            initial = a.copy()
            first = h[1].double()
            first_z = z[0, :, :2].double()
        side_delta = a[addr]-initial[addr]
        audit.append(dict(group=g, event=EVENTS[step], zmax=record['zmax'], zrel=record['zrel'],
                          raw=float((h[1].double()-pref[1].double()).norm()/pref[1].double().norm()),
                          static=float((h[1].double()-first).norm()/first.norm()),
                          zstatic=float((z[0, :, :2].double()-first_z).norm()/first_z.norm()),
                          local=norm(side_delta).tolist(), projected=norm(side_delta @ proj).tolist()))
    for k, x in [('signals', prepared), ('audit', audit)]:
        (out/(k+'.json')).write_text(json.dumps(x, allow_nan=False))
    (out/'index.json').write_text(json.dumps(dict(gpu=sha(gpu/'index.json'), model=B,
        signals=sha(out/'signals.json'), audit=sha(out/'audit.json'))))
    print('verified', len(audit), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
