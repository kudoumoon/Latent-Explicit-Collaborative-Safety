"""Label-free CPU inference for one movement, M15c/M16c geometry only."""
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68M_relations import transfer as t
from .core import require


def edges(public, bank):
    """Geometry slice of rigid_field.observations, no appearance inputs."""
    z = torch.as_tensor(public['z'][:, [24, 36, 42, 48]], dtype=torch.float32).flatten(2)
    align = t.rf.me.align
    addr, dx, dy = align.window('cpu')
    index = addr.clamp_min(0)
    spatial = ((dx.abs()+dy.abs()) == 0, dx.abs()/align.RADIUS, dy.abs()/align.RADIUS,
               (dx*dx+dy*dy).sqrt()/align.RADIUS)
    vis = (z[:, -1, None, :, None] > 0) & (z[:, :3, index] > 0) & (addr >= 0)
    geom = torch.stack([t.rf.me._geometry(z[0, -1], z[0, j], index, spatial)
                        for j in range(3)])[None].masked_fill(~vis[..., None], 0.)
    y, x = np.divmod(np.arange(align.N), 52)
    rays = np.stack([x*12+6, y*12+6, np.ones_like(x)], -1) @ np.linalg.inv(public['k'][0].astype(float)).T
    xyz = torch.as_tensor(public['z'][:, [24, 36, 42, 48]].reshape(1, 4, -1, 1)*rays,
                          dtype=torch.float32)
    require(torch.equal(xyz[:, -1], bank.xyz), 'decision frame')
    delta = (xyz[:, :3, index]-bank.xyz[:, None, :, None]).masked_fill(~vis[..., None], 0.)
    return t.rf.Edges(geom, None, None, vis, delta)


def public_input(r):
    require(set(r) == {'action', 'basis', 'pose', 'k', 'z'}, 'input contract')
    require(r['action'].shape == (3,) and r['basis'].shape == (3, 2), 'single movement')
    action = np.vstack([r['action'], r['basis'].T])
    pose = r['pose'].copy()
    require(np.allclose(pose[24:, :3, 3], 0., rtol=0, atol=1e-8), 'translation')
    # The manager has already moved all centres to the terminal camera grid.
    pose[24:] = np.eye(4)
    return dict(action=action[None], k=r['k'][None], pose=pose[None],
                valid=r['z'][None] > 0, z=r['z'][None])


@torch.no_grad()
def read(r, weights):
    p = public_input(r)
    features = t.tb.stable(p)
    bank = t.sf.tb.build(p, 'cpu')
    basis = np.linalg.qr(r['basis'])[0]
    require(np.allclose(bank.plane[0].numpy(), basis @ basis.T, atol=1e-6, rtol=0), 'plane')
    obs = edges(p, bank)
    valid = bank.valid & obs.visibility.any(-1).all(1)
    recent = valid & bank.available[:, :, 3]
    result = []
    for f in range(4):
        with np.load(weights/'fixed.npz') as par:
            fixed = float(t.tb.score_fixed(features, par, f)[0, 0])
        prob = {key: [] for key in ('zero', 'recent', 'geometry')}
        supports, offsets = [], []
        if not valid.any():
            result.append(dict(fold=f, fixed=fixed, zero=None, recent=None, geometry=None,
                               seeds=prob, nomination=None, centres=0, recent_centres=0,
                               supported=None, unavailable='no_shared_site'))
            continue
        for seed in (6801, 6802, 6803):
            ck = torch.load(weights/f'geometry_{seed}_{f}.pt', weights_only=True, map_location='cpu')
            net = t.sf.tb.Transport('geometry').eval()
            net.load_state_dict(ck['identity'])
            source = net(None, bank)[0]
            den = t.density.Density('geometry', **ck['density'])
            delta, _ = den.weights(obs, source, bank.xyz, np.arange(1))
            offsets.append(delta[0].double().numpy())
            paths = dict(zero=torch.zeros_like(delta), recent=bank.motion[:, :, 3].transpose(1, 2),
                         geometry=delta)
            for method, motion in paths.items():
                mask = recent if method == 'recent' else valid
                if not mask.any():
                    continue
                q = t.rf.support(bank, source, motion, mask)[:, 0]
                score = t.calibrated(q.amax(-1), ck['law']).item()
                prob[method].append(fixed+(1.-fixed)*score)
                if method == 'geometry':
                    supports.append(q[0].double().numpy())
        mean = np.mean(supports, axis=0)
        site = int(mean.argmax())
        nomination = None
        if mean[site] > 0:
            nomination = dict(site=site, point=bank.xyz[0, site].tolist(), support=float(mean[site]),
                              offset=np.mean(offsets, axis=0)[:, site].tolist())
        scores = {m: float(np.mean(v)) if v else None for m, v in prob.items()}
        result.append(dict(fold=f, fixed=fixed, **scores, seeds=prob, nomination=nomination,
                           centres=int(valid.sum()), recent_centres=int(recent.sum()),
                           supported=int((mean > 0).sum())))
    return result


def main():
    torch.manual_seed(0)
    stream = sys.stdin.buffer
    while (header := stream.read(8)):
        size = int.from_bytes(header, 'big')
        require(len(header) == 8 and 0 < size < 2000000, 'frame')
        raw = stream.read(size)
        require(len(raw) == size, 'payload')
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            item = read(dict(data), Path('/weights'))
        print(json.dumps(item, allow_nan=False), flush=True)
        print('processed one movement', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
