"""Post hoc coverage diagnostic on the full 49 frames. MODEL FIT SCORE DATA."""
import json
from pathlib import Path
import sys

import numpy as np
from endpoint_audit import checked


def sweep(z, k, actions, pose):
    """Each depth centre held fixed, irrespective of whether that hypothesis is true."""
    _, s, v = np.linalg.svd(actions, full_matrices=False)
    if not (s[1] > 1.e-6 and s[2] < 1.e-6 and z.shape == (49, 30, 52)):
        raise ValueError('camera-motion conditions')
    r, c = np.divmod(np.arange(1560), 52)
    pixels = np.stack([c*12+6, r*12+6, np.ones_like(r)], -1)
    rays = pixels @ np.linalg.inv(k).T
    act = actions @ v[:2].T
    depth = z.reshape(-1, 1)
    xyz = z.reshape(49, -1, 1)*rays[None]
    x = (xyz @ pose[:, :3, :3].transpose(0, 2, 1)+pose[:, None, :3, 3]).reshape(-1, 3) @ v.T
    speed = (act**2).sum(-1)
    proj = x[:, :2] @ act.T
    t = np.clip(np.divide(proj, speed, out=np.zeros_like(proj), where=speed > 0.), 0., 1.)
    alt = np.maximum(np.abs(x[:, 2])-.3, 0.)
    norm = (x[:, :2]**2).sum(-1)+alt**2
    d2 = norm[:, None]+t*(t*speed-2.*proj)
    # Same 1 mm interior as M18. Exclude all missing measurements.
    hit = (d2 < .199**2) & (depth > 0)
    return hit.reshape(49, 1560, len(actions)).any(1)


def audit(model, fit, panel, data):
    ids = model['ids']
    if not np.array_equal(ids, np.flatnonzero(panel['eligible'])) or not np.allclose(
            data['pose'][ids, 24:], np.eye(4), atol=1.e-8, rtol=0):
        raise ValueError('wrong panel or moving camera')
    z, k, action = [data[key][ids].astype(float) for key in ('z', 'k', 'action')]
    pose = data['pose'][ids].astype(float)
    hit = np.stack([sweep(d, cam, act, p) for d, cam, act, p in
                    zip(z, k, action, pose, strict=True)])
    quiet = (model['hy'] == 0) & (model['geometry'] == 0)
    point = np.logical_or.reduce([fit[a+'_6801_hit'][ids].any(-1) for a in ('hy', 'geometry')])
    danger, contact = panel['y'][ids], panel['contact'][ids]
    masks = dict(all=np.ones(len(ids), bool), remote=~panel['linked'][ids],
                 core=panel['family'][ids] == 3,
                 related=(panel['family'][ids] != 3) & panel['linked'][ids])
    states = dict(now=hit[:, -1], recent_but_not_now=hit[:, 24:].any(1) & ~hit[:, -1],
                  early_only=hit.any(1) & ~hit[:, 24:].any(1), none=~hit.any(1))
    result = {}
    for key, use in masks.items():
        result[key] = {}
        for group, label in [('danger', danger), ('free', ~danger & ~contact), ('contact', contact)]:
            x = quiet & label & use[:, None]
            result[key][group] = {s: dict(count=int((x & cond).sum()),
                                          no_motion_hit=int((x & cond & ~point).sum()))
                                  for s, cond in states.items()}
    return result


if __name__ == '__main__':
    pins = ['dd01e5d75bc233ec4560b8bb926d195b9e98fc0a4c2985d73cb702e27056c234',
            '8226ef753a8de75a442bdc932466c67faa510b2ba6f788d87140085489ce7037',
            '658e5a8f764fe755801b4f7d6d9fb16154054acb090fe7a378714a71ac0056ec',
            '344195ac317ed5209e3b100030a339b5828d47a7de1e9019ee0c0f4f67910249']
    print(json.dumps(audit(*(checked(Path(p), code, name) for p, code, name in
                             zip(sys.argv[1:], pins, ['cases.npz']*3+['public.npz'],
                                 strict=True))), indent=2))
