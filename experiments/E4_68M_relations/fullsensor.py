"""M24. Reproject every measured historical pixel. OUT DATA P0 ROOT. No labels."""
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from wms import smb_diverse
from . import expand, transfer as tr


SOURCE = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void trace(int T, int H, int W, int N, const double* z, const double* rays,
                      const double* tf, const double* actions, int32_t* dense,
                      int32_t* sparse, int32_t* first) {
    double far = 0.;
    for (int a=0;a<N;a++)
        far = std::max(far, std::hypot(actions[2*a],actions[2*a+1]));
    far = (far+.20)*(far+.20);
    for (int t=0;t<T;t++) {
        const double* m = tf+12*t;
        for (int i=0;i<W*H;i++) {
            double d=z[t*W*H+i];
            if (!(d>0.)) continue;
            const double* ray=rays+3*i;
            auto at=[&](int r) {
                const auto row=m+4*r;
                return (row[0]*ray[0]+row[1]*ray[1]+row[2]*ray[2])*d+row[3];
            };
            double h=std::max(std::abs(at(2))-.30, 0.);
            if (h>=.199) continue;
            double x=at(0), y=at(1);
            if (x*x+y*y>far) continue;
            for(int a=0;a<N;a++) {
                double b=actions[2*a], c=actions[2*a+1], len=b*b+c*c;
                double u=len>0 ? std::clamp((x*b+y*c)/len,0.,1.) : 0.;
                double dx=x-u*b, dy=y-u*c;
                if (dx*dx+dy*dy+h*h < .199*.199) {
                    int j=t*N+a;
                    if (dense[j]++==0) first[j]=i;
                    if ((i%W)%12==6 && (i/W)%12==6) sparse[j]++;
                }
            }
        }
    }
}
"""


def build(folder):
    lib = Path(folder)/'depth.so'
    subprocess.run(['g++', '-std=c++17', '-O3', '-ffp-contract=off', '-fPIC', '-shared',
                    '-o', str(lib), '-x', 'c++', '-'], input=SOURCE.encode(), check=True)
    fn = ctypes.CDLL(str(lib)).trace
    fn.restype = None
    fn.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*7
    return fn


def sweep(fn, depth, k, pose, actions):
    z, k, pose, actions = [np.ascontiguousarray(v, dtype=np.float64)
                           for v in (depth, k, pose, actions)]
    t, h, w = z.shape
    n = len(actions)
    check(pose.shape == (t, 4, 4) and k.shape == (3, 3) and actions.shape == (n, 3)
          and z.size < 2**31 and n*t < 2**31 and n >= 3
          and all(np.isfinite(a).all() for a in (z, k, pose, actions)), 'input layout')
    _, s, v = np.linalg.svd(actions, full_matrices=False)
    check(s[1] > 1.e-6 and s[2] < 1.e-6, 'planar movement')
    y, x = np.indices((h, w))
    rays = np.ascontiguousarray(np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(k).T)
    tf = np.ascontiguousarray(v @ pose[:, :3, :])
    act = np.ascontiguousarray(actions @ v[:2].T)
    dense, sparse = np.zeros((2, t, n), np.int32)
    first = np.full_like(dense, -1)
    fn(t, h, w, n, *(a.ctypes.data for a in (z, rays, tf, act, dense, sparse, first)))
    check(np.all(dense >= sparse) and np.array_equal(first >= 0, dense > 0), 'pixel nesting')
    return dense, sparse, first


def main(out, data, p0, root):
    check(digest(data/'done.json') == tr.wide.DATA, 'M3 identity')
    check(digest(data/'public.npz') == json.loads((data/'done.json').read_text())['public'],
          'public observations')
    rows, eligible = expand.roster(p0, root)
    with np.load(data/'public.npz') as x:
        obs = {key: x[key] for key in ('k', 'pose', 'action', 'z', 'valid', 'rgb')}
    ids = np.flatnonzero(tr.eligible(obs['pose']))
    check(len(ids) == 162, 'M23 eligible histories')
    stats = []
    with tempfile.TemporaryDirectory() as tmp:
        fn = build(tmp)
        for i, h in enumerate(ids):
            sample = smb_diverse.load(root, eligible[rows[h]['trial']], depth=True)
            _, centres = expand.sensor_views(sample)
            check(all(np.array_equal(centres[k], val[h]) for k, val in obs.items()), 'sensor alignment')
            stats.append(sweep(fn, sample['depth_m'], centres['k'], centres['pose'], centres['action']))
            if i % 10 == 0:
                print('verified history', i+1, 'of', len(ids), flush=True)
    counts, subcounts, first = np.asarray(stats).transpose(1, 0, 2, 3)
    files = {'cases.npz': tr.signature_targets.save(
        out, 'cases.npz', ids=ids, dense=counts>0, sparse=subcounts>0,
        pixel_count=counts, centre_count=subcounts, first_pixel=first)}
    seal(out, data=tr.wide.DATA, script=digest(Path(__file__)), files=files,
         compiler=subprocess.check_output(['g++', '--version'], text=True).splitlines()[0],
         scope='historical depth points held fixed, no current validity, clearance or owner claim')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
