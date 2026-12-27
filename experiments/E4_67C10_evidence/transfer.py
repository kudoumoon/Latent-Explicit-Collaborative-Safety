"""Fixed training-group weights. Transfer content only through within-triad contrasts."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix

from scripts.gpu_prepared import prepared
from experiments.E4_67C9_motion.prepare import save, sha
from wms.safemove import require
from wms.smb import Development
from .field_fit import feed
from .sparse import SIGMA


def weights(x, batches):
    # x is [positions, histories, channels]. Last history below is a fixed training template.
    a = F.normalize(x, dim=-1, eps=1e-12)
    q = torch.cat((a[:, 231:], a[:, :1]), dim=1)
    c = torch.bmm(q, a[:, batches.reshape(-1)].transpose(1, 2))
    c = c.reshape(len(a), 91, 77, 3)
    delta = c-c.mean(-1, keepdim=True)
    scale = delta.square().mean(-1, keepdim=True).sqrt()
    z = torch.where(scale > 1.e-12, delta/scale.clamp_min(1.e-12), 0.)
    return z.softmax(-1), scale.squeeze(-1)


def triads(root, prep):
    lookup = json.loads((prep/'private.json').read_bytes())
    groups = {x['trial']: x['group'] for x in Development(root, split='train').roster('counterfactual')}
    order = {}
    for i in range(231):
        order.setdefault(groups[lookup[f'{i:03d}']['trial']], []).append(i)
    ids = np.array(list(order.values()))
    require(ids.shape == (77, 3) and np.array_equal(np.sort(ids.ravel()), np.arange(231)), 'triads')
    return ids


def queries(samples, groups):
    actions = np.stack([g[-1].numpy() for g, _, _ in samples])
    keep = np.linalg.norm(actions, axis=-1) > 0.
    require((keep.sum(1) == 33).all(), 'scope')
    bank = actions[:231][keep[:231]].reshape(231, 33, 3)[groups]
    require((bank == bank[:, :1]).all(), 'unregistered commands')
    y = csr_matrix(np.vstack([a[2].numpy()[keep[i]] for i, a in enumerate(samples[:231])]))
    support = y.reshape((231, -1)).tocsr()
    require(support.nnz == 466973, 'label count')
    active = (np.stack([np.asarray(y[33*i:33*i+33].max(0).toarray()).ravel()
                        for i in range(231)])[groups].any(1)).T
    code = np.full(active.shape, -1, dtype=np.int64)
    code[active] = np.arange(active.sum())
    return actions[231:], bank[:, 0], y, active, code


def points(bank, groups, y, code, action):
    diff = bank-action
    dist = np.einsum('ijk,ijk->ij', diff, diff)
    j = dist.argmin(1)
    w = np.exp(-dist[np.arange(77), j]/(2*SIGMA**2))
    w /= w.sum()
    rows, address = y[(33*groups+j[:, None]).ravel()].nonzero()
    key = code[address, rows//3]
    require((key >= 0).all(), 'unregistered positives')
    return key, rows % 3, address, w[rows//3]


def device_weights(samples, groups, active):
    """Stream exact rows. No prior, held evidence, or mixed precision in similarity."""
    ids = torch.from_numpy(groups).cuda()
    tables, statistics = {}, {}
    def collect(tag, alpha, start, shifted=False):
        if shifted:
            alpha = alpha.view(-1, 52, 91, 77, 3).roll(26, 1).flatten(0, 1)
        where = np.nonzero(active[start:start+len(alpha)])
        a = alpha[torch.from_numpy(where[0]).cuda(), :, torch.from_numpy(where[1]).cuda()]
        tables.setdefault(tag, []).append(a.cpu().numpy())

    for t in range(12):
        for field in ('H', 'Z', 'rgb'):
            if field == 'rgb':
                raw = torch.stack([x['rgb'][4*t:4*t+5:4] for _, x, _ in samples]).cuda()
                raw = raw.reshape(321, 2, 30, 12, 52, 12, 3).transpose(3, 4).flatten(4)
            else:
                raw = torch.stack([x[field][t:t+2] for _, x, _ in samples]).cuda()
            for r in range(0, 30, 5):
                offset = (t*30+r)*52
                p = raw[:, :, r:r+5].flatten(2, 3).permute(1, 2, 0, 3).double()
                for name, v in [(field, p[0]), ('d'+field, p[1]-p[0])]:
                    alpha, scale = weights(v, ids)
                    a, g = np.nonzero(active[offset:offset+len(alpha)])
                    val = scale[torch.from_numpy(a).cuda(), :90, torch.from_numpy(g).cuda()]
                    statistics.setdefault(name, []).append(val.cpu().numpy())
                    collect(name, alpha, offset)
                    if field == 'H':
                        collect(name+'_shift', alpha, offset, True)
                del p, v, alpha
            del raw
        print('slot', t, 'peak', torch.cuda.max_memory_allocated(),
              torch.cuda.max_memory_reserved(), flush=True)
    spread = {k: np.concatenate(v) for k, v in statistics.items()}
    stats = {k: dict(count=v.size, flat=int((v <= 1.e-12).sum()),
                     tiny=int((v <= 1.e-6).sum()), median=float(np.median(v))) for k, v in spread.items()}
    return {k: np.concatenate(v) for k, v in tables.items()}, stats


def bounds(idx, addr, w):
    """Tight within-group envelope for 3-way population-standardized logits."""
    low = 1/(1+2*np.exp(3/np.sqrt(2)))
    high = 1/(1+2*np.exp(-3/np.sqrt(2)))
    _, first, multiplicity = np.unique(idx, return_index=True, return_counts=True)
    def chart(values):
        return np.bincount(addr[first], weights=w[first]*np.array(values)[multiplicity],
                           minlength=18720)
    return chart([0, low, 1-high, 1.]), chart([0, high, 1-low, 1.])


def proposal(q):
    i = int(q.argmax())
    require(0 <= q[i] <= 1+1.e-12, "mass normalization")
    return (i, min(q[i], 1.), q.sum())


def evaluate(actions, bank, groups, y, code, tables):
    names = ['prior']+[n+s for n in tables for s in ('', '_template', '_opposite')]
    output = {n: np.zeros((90, 34, 3), dtype=np.float64) for n in names}
    possible = np.zeros((90, 34, 2340), dtype=np.uint8)
    for h, a in enumerate(actions):
        for j, move in enumerate(a):
            if not move.any():
                continue
            idx, arm, addr, w = points(bank, groups, y, code, move)
            def field(mass):
                return np.bincount(addr, weights=mass, minlength=18720)
            prior = field(w/3)
            output['prior'][h, j] = proposal(prior)
            lower, upper = bounds(idx, addr, w)
            eligible = upper+1.e-10 >= lower.max()
            possible[h, j] = np.packbits(eligible)
            for name, v in tables.items():
                direct = field(w*v[idx, h, arm])
                fixed = field(w*v[idx, 90, arm])
                require((direct >= lower-1.e-10).all() and (direct <= upper+1.e-10).all()
                        and eligible[direct.argmax()], 'outside attainable set')
                output[name][h, j] = proposal(direct)
                output[name+'_template'][h, j] = proposal(fixed)
                output[name+'_opposite'][h, j] = proposal(field(w*(1-v[idx, h, arm])*.5))
    return output, possible


def main(out, root, prep, pilot, full, control, task, *parts):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    groups = triads(root, prep)
    samples = feed(prep, pilot, full, parts)
    actions, bank, y, active, code = queries(samples, groups)
    print('active address groups', active.sum(), flush=True)
    lease = prepared(control, 0, task, 24576, 390)
    require(lease['free_bytes'] >= 23*2**30, 'post-context allocation margin')
    start = time.monotonic()
    tables, stats = device_weights(samples, groups, active)
    print('device reads', time.monotonic()-start, flush=True)
    del samples
    output, possible = evaluate(actions, bank, groups, y, code, tables)
    with (out/'predictions.npz').open('xb') as f:
        np.savez(f, **output)
    with (out/'envelope.npz').open('xb') as f:
        np.savez_compressed(f, possible=possible)
    save(out/'lease.json', lease)
    save(out/'spread.json', stats)
    save(out/'done.json', dict(predictions=sha(out/'predictions.npz'), names=list(output),
                              spread=sha(out/'spread.json'), envelope=sha(out/'envelope.npz'), lease=sha(out/'lease.json'),
                              prep=sha(prep/'done.json'), parts=[sha(p/'done.json') for p in parts],
                              peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved()))


if __name__ == '__main__':
    dest, root, prep, pilot, full, control, task, *parts = sys.argv[1:]
    main(*map(Path, (dest, root, prep, pilot, full, control)), task, *map(Path, parts))
