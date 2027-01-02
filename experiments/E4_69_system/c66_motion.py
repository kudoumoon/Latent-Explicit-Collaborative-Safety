"""C66-B. Compare predicted movement on the same physical ray. No new decision."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from .c65 import BASE, checked, require, save
from .t3_link import SEEDS, SOURCES, h

T = np.arange(4, 25)


def distances(nodes, camera, path):
    xyz = nodes @ camera[:3, :3].T
    y = np.maximum(abs(xyz[:, :, 1])-.30, 0.)
    return np.sqrt((xyz[:, :, 0]-path[T, None, 0])**2+y*y
                   +(xyz[:, :, 2]+path[T, None, 1])**2)


def summary(d, u, site, old):
    free = np.arange(1560) != site
    a, b = np.unravel_index(d.argmin(), d.shape)
    return dict(fixed=float(d[u, site]), site=float(d[:, site].min()),
                prior=float(d[:, old].min()) if old.any() else None,
                rest=float(d[:, free].min()), all=float(d[a, b]),
                when=int(T[a]), where=int(b), hits=int((d.min(0)<.199).sum()))


def scan(data, fold, cam, z, k, path, proof):
    v, u = np.divmod(np.arange(1560), 52)
    rays = np.stack([12*u+6, 12*v+6, np.ones(1560)], 1) @ np.linalg.inv(k).T
    xyz = rays*z[-1, :, None]
    require((z[[24, 36, 42, 47, 48]] > 0).all(), 'missing centre')
    static = distances(xyz[None], cam, path)
    a, b = map(int, np.unravel_index(static.argmin(), static.shape))
    old = static.min(0)<.199
    out = dict(static=summary(static, a, b, old), fields={})
    reference = None
    if proof:
        y, x = divmod(proof['pixel'][1], 624)
        site = y//12*52+x//12
        j = proof['j']-4
        require(proof['t']==0 and x%12==y%12==6 and
                abs(static[j, site]-proof['distance'][1])<1e-6, 'historical pixel')
        reference = j, site
        out['witness'] = dict(site=site, tick=int(T[j]),
                              depth_m=[float(z[t, site]) for t in (24, 36, 42, 47, 48)])
    record = json.loads(data['record'].item())
    for tag, source in SOURCES.items():
        reading = record[source]
        seeds = []
        for seed in SEEDS:
            nodes = data[f'{fold}_{seed}_{source}']
            require(np.array_equal(nodes[0], xyz.astype(np.float32)) and
                    np.isfinite(nodes).all(), 'centre binding')
            times = np.array([0, 6, 12, 24])
            hi = np.searchsorted(times, T)
            w = ((T-times[hi-1])/(times[hi]-times[hi-1]))[:, None, None]
            forecast = (1-w)*nodes[hi-1]+w*nodes[hi]
            d = distances(forecast, cam, path)
            row = summary(d, a, b, old)
            row['seed'] = int(seed)
            if reference:
                j, site = reference
                row.update(witness=summary(d, j, site, old),
                           drift=float(np.linalg.norm(forecast[j, site]-nodes[0, site])))
            seeds.append(row)
        out['fields'][tag] = dict(seeds=seeds, hard=reading['hard_site'],
                                  soft=reading['soft_sites'], risk=reading['probability'])
    return out


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def run(out, root, bank, sealed):
    meta = json.loads((BASE/'c53/jobs.json').read_bytes())
    pins = next(j['files'] for j in meta['runs'] if j['mode']=='v2')
    cases = json.loads(checked((sealed/'sealed.json').read_bytes(), pins['sealed.json']))
    prefix = h.c.loads(BASE/'c66/prefix.json',
                       'b22e9f708a8a0463ea788f872f0d3bf2b7d8d6b7c318594fcbfa84dfb72310cf')
    refs = {x['i']:x['proof'] for x in prefix if x['arm']=='grid'}
    keys = h.c.loads(bank/'archive_c1/e469prepare2/keys.json',
                     'ae0277f919556332b7d0a591912004954bfd07005d658391c35b5ede08aa5fa4')
    raw = checked((root/'samples.csv').read_bytes(), h.c.strips.INDEX)
    panel = [r for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
             if r['direction']=='P1' and r['protocol']=='core' and r['pool']=='v1_main']
    rows = []
    for i in sorted(refs):
        key = keys[i]
        with zipfile.ZipFile(root/panel[i//4]['path']) as pack:
            blob = checked(pack.read(f'inputs/history{i//2%2}.npz'), key['fingerprint'])
        with np.load(io.BytesIO(blob)) as f:
            cam, k, depth = f['camera'][-1], f['K'], f['depth']
            path = f['trajectory'][key['slot']]
            require(np.array_equal(f['valid'], depth>0), 'validity')
            identity = dict(archive=key['fingerprint'], rotation=digest(cam),
                            intrinsic=digest(k), depth=digest(depth[-1]), rgb=digest(f['rgb'][-1]),
                            grid=digest(depth[-1, 6::12, 6::12]), trajectory=digest(path))
        z = depth[:, 6::12, 6::12].reshape(49, 1560)
        name = f'pred{i}.npz'
        with np.load(io.BytesIO(checked((sealed/name).read_bytes(), pins[name]))) as data:
            row = scan(data, cases[str(i)]['fold'], cam, z, k, path, refs[i])
        rows.append(dict(i=i, identity=identity, **row))
    require(len(rows)==16, 'panel')
    save(out/'motion.json', rows)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
