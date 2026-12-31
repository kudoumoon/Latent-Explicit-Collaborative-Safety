"""M25. Local measured support alongside a movement. No targets. OUT DATA FIT CAP B1 B2 B9 B10."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import choice, transfer as tr, wide_bank as wb
from .curve_fit import pinned
from .fullsensor_score import PINS


def address(z, k, pose, actions):
    """Soft nearest measured points. The start must not dominate the whole path."""
    a = actions.astype(float)
    _, s, v = np.linalg.svd(a, full_matrices=False)
    check(s[1] > 1.e-6 and s[2] < 1.e-6, 'action plane')
    y, x = np.indices(wb.GRID)
    uv = np.stack((x*12+6, y*12+6, np.ones_like(x)), -1).reshape(-1, 3)
    rays = uv @ np.linalg.inv(k.astype(float)).T
    taps = list(wb.TAPS)
    depth = z[taps].reshape(len(taps), -1).astype(float)
    p = pose[taps].astype(float)
    points = depth[..., None]*rays
    xyz = (points @ p[:, :3, :3].transpose(0, 2, 1) + p[:, None, :3, 3]) @ v.T
    plane, height = xyz[..., :2], np.maximum(np.abs(xyz[..., 2])-.30, 0.)
    planar = a @ v[:2].T
    proj = planar @ plane.reshape(-1, 2).T
    norm = (planar**2).sum(1, keepdims=True)
    # Restrict to the latter 3/4 for context selection only. STOP uses the origin.
    u = np.clip(np.divide(proj, norm, out=np.zeros_like(proj), where=norm>0), .25, 1.)
    dist2 = ((plane**2).sum(-1)+height**2).reshape(1, -1)+u*(u*norm-2*proj)
    dist = np.sqrt(np.maximum(dist2, 0.))
    # Per-frame nearest-distance origin, normalized over valid pixels within each tap.
    scores = np.where(depth[None]>0, -dist.reshape(len(a), *depth.shape)/.20, -np.inf)
    present = (depth>0).any(-1)
    check(present.any(), 'history without a single valid tap')
    weights = np.exp(scores - np.where(present[None,:,None], scores.max(-1, keepdims=True), 0.))
    weights /= np.where(present[None,:,None], weights.sum(-1, keepdims=True), 1.)
    weights /= present.sum()
    check(np.allclose(weights.sum((1,2)), 1.), 'attention mass')
    return weights


def pool(hidden, weights):
    """Hold pooling support constant when substituting the wrong image columns."""
    n, t, w = weights.shape
    check(hidden.shape[:2] == (t, w) and w == np.prod(wb.GRID), 'tap geometry')
    swapped = weights.view(n, t, *wb.GRID).roll(wb.GRID[1]//2, dims=-1).reshape(n, -1)
    features = torch.cat([weights.flatten(1), swapped]) @ hidden.flatten(0, 1)
    return features[:n], features[n:], hidden.mean((0, 1))


def public_inputs(data):
    check(digest(data/'done.json') == tr.wide.DATA and
          digest(data/'public.npz') == json.loads((data/'done.json').read_bytes())['public'],
          'sensor file')
    with np.load(data/'public.npz') as z:
        public = {k: z[k] for k in ('action', 'k', 'pose', 'z', 'rgb')}
    ids = np.flatnonzero(tr.eligible(public['pose']))
    check(len(ids) == 162, 'panel')
    return ids, public


def stream(ids, folders):
    def read(h):
        buf = torch.empty(1, len(wb.TAPS), 1560, len(wb.LAYERS)*wb.WIDTH, dtype=wb.DT)
        choice.recover_points(int(h), folders, buf)
        return buf
    with ThreadPoolExecutor(3) as ex:
        ready = {}
        for j, h in enumerate(ids):
            for i in range(j, min(j+4, len(ids))):
                if i not in ready:
                    ready[i] = ex.submit(read, ids[i])
            yield h, ready.pop(j).result()


@torch.no_grad()
def main(out, data, fit, cap, *batches):
    check(pinned(out, fit) == PINS['fit'], 'capture manifest')
    pins = json.loads((fit/'done.json').read_bytes())['batches'][1:]
    check([digest(cap/'done.json'), *(pinned(out, d) for d in batches)] == pins, 'capture hashes')
    ids, x = public_inputs(data)
    dev = tr.base.setup()
    output = {}
    for i, (h, buf) in enumerate(stream(ids, (cap, *batches))):
        q = address(*(x[k][h] for k in ('z', 'k', 'pose', 'action')))
        hidden = wb.select(buf, np.arange(1), dev)[0]
        local, shifted, global_feature = pool(hidden, torch.tensor(q, device=dev, dtype=torch.float32))
        taps = list(wb.TAPS)
        rgb = x['rgb'][h, taps].reshape(len(taps), 1560, 3)/255.
        depth = x['z'][h, taps].reshape(len(taps), 1560, 1)
        rgbd = np.concatenate([rgb, depth, rgb**2, depth**2], axis=-1)
        values = dict(local=local.cpu().numpy(), shifted=shifted.cpu().numpy(),
                      scene=global_feature.cpu().numpy(),
                      rgbd=np.einsum('atw,twc->atc', q, rgbd).reshape(len(q), -1),
                      top=q.argmax(-1), mass=q.max(-1))
        for k, val in values.items():
            check(np.isfinite(val).all(), k)
            if not i:
                output[k] = np.empty((len(ids), *val.shape), val.dtype)
            output[k][i] = val
        if i % 10 == 0:
            print('extracted', i+1, 'of', len(ids), flush=True)
        del hidden, local, shifted, global_feature, buf
    path = out/'cases.npz'
    with path.open('xb') as f:
        np.savez(f, ids=ids, **output)
    seal(out, data=tr.wide.DATA, files={path.name:digest(path)}, captures=pins,
         fit=PINS['fit'], taps=list(wb.TAPS), layers=list(wb.LAYERS),
         max_allocated=torch.cuda.max_memory_allocated(), script=digest(Path(__file__)),
         scope='Frozen HY. Neighbourhood is not a collision witness or permission.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
