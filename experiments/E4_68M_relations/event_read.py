"""M30. OUT DATA FIT CAP B1 B2 B9 B10. No labels or fitted support scores."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import indirect_read as ir
from .leverage import check, digest, seal, pinned

ENDS = np.array((.25, .5, 1.))
STARTS = np.array((0., .25, .5))
HISTORY = [44, 36, 24]


def weights(z, k, actions):
    """[3 intervals,2 observations,action,ray]. Recent stationary cameras only."""
    a = actions.astype(float)
    _, s, v = np.linalg.svd(a, full_matrices=False)
    check(s[1] > 1.e-6 and s[2] < 1.e-6, 'movement plane')
    y, x = np.indices(ir.wb.GRID)
    uv = np.stack((x*12+6, y*12+6, np.ones_like(x)), -1).reshape(-1, 3)
    rays = uv @ np.linalg.inv(k.astype(float)).T @ v.T
    dept = z[np.column_stack([[48]*3, HISTORY])].astype(float).reshape(3, 2, 1, -1)
    valid = dept > 0.
    check(valid.any(-1).all(), 'empty observation')
    world = dept[..., None]*rays
    height = np.maximum(np.abs(world[..., 2])-.30, 0.)
    line = a @ v[:2].T
    along = np.einsum('ij,tamkj->taik', line, world[..., :2])
    length = np.linalg.norm(a, axis=1)[None, None, :, None]
    where = np.divide(along, length**2, out=np.zeros_like(along), where=length>0)
    u = np.clip(where, STARTS[:, None, None, None], ENDS[:, None, None, None])
    d = np.sqrt(np.maximum(0., np.square(world[..., :2]).sum(-1)+height**2
                           +u*(u*length**2-2*along)))
    logits = np.where(valid, -d/.20, -np.inf)
    q = np.exp(logits-logits.max(-1, keepdims=True))
    q /= q.sum(-1, keepdims=True)
    check(np.allclose(q.sum(-1), 1.) and np.isfinite(q).all(), 'mass')
    near = (q*d).sum(-1)
    geo = np.stack((.20/(.20+near), .20/(.20+np.where(valid, d, np.inf).min(-1)),
                    (q*(d < .199)).sum(-1), (q*(d <= .201)).sum(-1),
                    (q*u).sum(-1), q.max(-1), (q*q).sum(-1),
                    (q*np.arcsinh(dept/.20)).sum(-1)), -1)
    return q, geo.transpose(2, 0, 1, 3).reshape(len(a), 3, -1)


def read(h, x, hidden):
    q, geo = weights(x['z'][h], x['k'][h], x['action'][h])
    taps = list(ir.wb.TAPS)
    order = [taps.index(t) for t in HISTORY]
    current, past = hidden[taps.index(48)], hidden[order]
    tensor = torch.as_tensor(q, device=hidden.device, dtype=hidden.dtype)
    now, old = tensor[:, 0], tensor[:, 1]
    shifted = old.unflatten(-1, ir.wb.GRID).roll(ir.wb.GRID[1]//2, -1).flatten(-2)
    other = now.unflatten(-1, ir.wb.GRID).roll(ir.wb.GRID[1]//2, -1).flatten(-2)
    stamp = now @ current
    out = dict(current=stamp, local=old @ past-stamp, shifted=shifted @ past-other @ current,
               wrong_time=old @ past.roll(1, 0)-stamp)
    values = {k: v.transpose(0, 1).contiguous().cpu().numpy() for k, v in out.items()}
    values['scene'] = (past.mean(1)-current.mean(0)).cpu().numpy()
    index = np.column_stack([[48]*3, HISTORY])
    rgb = x['rgb'][h, index].reshape(3, 2, -1, 3)/255.
    d = x['z'][h, index].astype(float).reshape(3, 2, -1, 1)
    channels = np.concatenate([rgb, d, rgb**2, d**2], -1)
    pooled = np.einsum('tsak,tskd->atsd', q, channels)
    values.update(rgbd=pooled[:, :, 1]-pooled[:, :, 0], geom=geo, address=q.argmax(-1),
                  mass=q.max(-1), action=x['action'][h])
    return values


@torch.no_grad()
def main(out, data, fit, cap, *batches):
    check(pinned(out, fit) == ir.PINS['fit'], 'capture manifest')
    pins = json.loads((fit/'done.json').read_bytes())['batches'][1:]
    check([digest(cap/'done.json'), *(pinned(out, d) for d in batches)] == pins, 'capture hashes')
    ids, x = ir.public_inputs(data)
    dev = ir.tr.base.setup()
    output = {}
    for i, (h, buf) in enumerate(ir.stream(ids, (cap, *batches))):
        native = ir.wb.select(buf, np.arange(1), dev)[0]
        for k, v in read(h, x, native).items():
            check(np.isfinite(v).all(), 'feature '+k)
            if not i:
                output[k] = np.empty((len(ids), *v.shape), v.dtype)
            output[k][i] = v
        if i % 10 == 0:
            print('encoded', i+1, '/', len(ids), flush=True)
        del native, buf
    files = {}
    for k, v in dict(ids=ids, **output).items():
        path = out/(k+'.npy')
        with path.open('xb') as fp:
            np.save(fp, v, allow_pickle=False)
        files[path.name] = digest(path)
    seal(out, files=files, data=ir.tr.wide.DATA, script=digest(Path(__file__)), captures=pins,
         layers=list(ir.wb.LAYERS), times=HISTORY, ends=ENDS.tolist(), observations=len(ids),
         max_allocated=torch.cuda.max_memory_allocated(),
         scope='Paired local observations. A feature difference includes support changes. '
               'Historical taps are contextualized and do not establish material identity.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
