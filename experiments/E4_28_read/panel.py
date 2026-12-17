"""Only committed sensor data, frozen archives and candidate commands here."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from experiments.E4_02_history.analyze import audit_gpu, check
from experiments.E4_27_binding.bind import frames, b, MM, scene, DirectedMemory, check_rays, address


def pool(x):
    """T H W C -> side × time/row × C."""
    t, h, w, c = x.shape
    check(t == 2 and h % 2 == w % 2 == 0, 'lattice')
    return x.reshape(t, 2, h//2, 2, w//2, c).mean((2, 4)).transpose(2, 0, 1, 3).reshape(2, 4, c)


def anchor(seed, world, full):
    mem = DirectedMemory('pose')
    obs = frames(seed, world)
    b._bounded(mem, obs, {})
    snap = mem.snapshot()
    check_rays(snap, obs)
    before = snap.digest()
    anchors, geo, idx, direct = [], [], [], []
    for side, sign in scene._SIGN.items():
        eye = np.array([0., 0., 1.])
        def path(mm):
            return np.stack([eye, eye+[sign*mm/1000, 0., 0.], eye])
        row = snap.query(side, path(920))
        s = row['source']
        check(s is not None, 'missing surface, retain as unresolved and stop')
        t, v, u = address(s['tick'], s['pixel'])
        idx.append((t, v, u) if full else (t, v//15, u//26))
        anchors.append((t, v, u, 1))
        geo.append([sign*s['xyz'][0], *s['xyz'][1:]])
        direct.append([(snap.query(side, path(mm))) for mm in MM])
    check(mem.snapshot().digest() == before and not snap.reason, 'memory drift')
    return idx, np.array(anchors), np.array(geo), direct


def strip(x):
    return pool(np.concatenate([x[1:3, :, :8], x[1:3, :, -8:]], axis=2))


def primary():
    from experiments.E4_29_increment.fit import bf
    from experiments.E4_29_increment.run import ledgers, table
    old, _ = ledgers()
    enc = table(old, 'encode', 'seed world')
    writes = table(old, 'write', 'seed world')
    root = Path(os.environ['FEATURES'])
    for s in scene.SEEDS:
        for w in scene.WORLDS:
            ref = enc[s, w]
            p = Path(os.environ['PANEL'])/'past'/f'{s}_{w}.npz'
            check(sha256(p.read_bytes()).hexdigest() == ref['file_sha256'], 'RGB pin')
            with np.load(p, allow_pickle=False) as f:
                rgb = f['rgb']
            check(sha256(rgb.tobytes()).hexdigest() == ref['rgb'], 'RGB')
            x = rgb[[4, 8, 12]].astype(np.float32).reshape(3, 30, 16, 52, 16, 3).mean((2, 4))
            z = bf(root/f'vae_{s}_{w}.npy', (32, 4, 30, 52), ref['z'])
            h = bf(root/f'b33_{s}_{w}.npy', (4, 30, 52, 2048), writes[s,w]['hidden'][3])
            yield s, w, h, strip(h), strip(z.transpose(1, 2, 3, 0)), pool(
                np.concatenate([x[:2, :, :8], x[:2, :, -8:]], axis=2)), pool(x[[2, 2]])


def archive():
    root = Path(os.environ['W'])/'E4 v1/e4-02-history/outputs/E4_02_history/run_20261217_084948_071640'
    check(sha256((root/'events.jsonl').read_bytes()).hexdigest()
          == 'a87d6c3260646ef98603d84e9e793579fd375063e60fafb5fde99225310c6801', 'E402 ledger')
    bank, _, audit, _ = audit_gpu(root)
    for row, x in zip(audit['hashes'], bank, strict=True):
        h = x['write_33']
        yield row['seed'], row['world'], h, pool(h[1:3]), pool(
            x['vae'][1:3].transpose(0, 2, 3, 1)), pool(x['rgb'][[4, 8]].transpose(
                0, 2, 3, 1)), pool(x['rgb'][[12, 12]].transpose(0, 2, 3, 1))


def load(full):
    rows, direct, names = [], [], []
    for s, w, h, content, vae, rgb, current in (primary() if full else archive()):
        idx, coords, geo, observed = anchor(s, w, full)
        exact = np.stack([h[k] for k in idx])
        def tiles(a):
            return np.repeat(a[:, None], 4, axis=1)
        rows.append(dict(action=np.zeros((2, 4, 1)), current=current, rgb=rgb, vae=vae,
                         early=content, late=content, address=tiles(coords), witness=tiles(exact),
                         geometry=tiles(geo), combined=tiles(np.column_stack([exact, geo]))))
        direct.append(observed)
        names.append([s, w])
        print('panel', s, w, flush=True)
    return names, {k: np.stack([r[k] for r in rows]).astype('f') for k in rows[0]}, direct
