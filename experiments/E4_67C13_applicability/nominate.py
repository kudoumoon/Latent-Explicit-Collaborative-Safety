"""C13-G1. Seal historical address plans. No evaluator, no development outcomes."""
import json
from pathlib import Path
import sys
import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz, _checked, PINS, CAL
from experiments.E4_67C11_value import motion_votes as mv
from experiments.E4_67C11_value.foreground_score import read_blind, B3
from experiments.E4_67C11_value.pair_run import B4
from experiments.E4_67C11_value.loc_metrics import _select
from experiments.E4_67C11_value.paired_check import _xyz, _calibration


def sample(x):
    _, t, r, c = mv._addresses(None)
    k, pose, time = _calibration(*(x[key] for key in CAL))
    depth = x['depth_m'][t, r, c].astype(float)
    xyz = _xyz(k, pose, t, r, c, depth)
    valid = depth > 0.
    return xyz, valid, (time[t]-time[-1])


def geometry(x):
    xyz, valid, _ = sample(x)
    k = x['K_rgb']
    z = xyz[:, 2]
    uv = np.rint(xyz[:, :2]*np.diag(k)[:2]/np.maximum(.05, z[:, None])+k[:2, 2]).astype(int)
    ok = valid & (z > .05) & ((uv >= 1) & (uv < [623, 359])).all(1)
    i = np.flatnonzero(ok)
    u, v = uv[i].T
    patch = np.min([x['depth_m'][-1, v+b, u+a] for b in (-1, 0, 1) for a in (-1, 0, 1)], axis=0)
    change = np.zeros(mv.COUNT)
    change[i] = np.maximum(0., patch-z[i])
    reach = valid & (abs(xyz[:, 1]) <= .5)
    near = np.where(reach, 1./(.2+np.linalg.norm(xyz, axis=1)), 0.)
    return dict(near=near, reveal=change, near_reveal=near*change/(change+.16))


def main(out, prep, writer, screen):
    s = read_blind(writer, B4, screen)
    meta = check(prep, PINS['prep1'])
    pins = json.loads(_checked(prep/'geo/index.json', meta['geo']))
    depth = []
    for h in range(90):
        key = f'{231+h:03d}'
        x = _npz(prep/'geo'/(key+'.npz'), pins[key], (*CAL, 'actions_m', 'depth_m'))
        depth.append(geometry(x))
    for k in depth[0]:
        s[k] = np.stack([d[k] for d in depth])
    plans = {k: _select(x)[1] for k, x in s.items()}
    require(all((v.reshape(90, 12, 12)//mv.CELLS == np.arange(12)[:, None]).all()
                for v in plans.values()), 'slot budget')
    with (out/'selected.npz').open('xb') as f:
        np.savez(f, **plans)
    dump(out/'done.json', dict(prep=PINS['prep1'], writer=B4, screen=B3,
                               methods=sorted(plans), selected=digest(out/'selected.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
