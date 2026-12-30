"""J2. Exchange contextualized HY contributions at the readout, not physical pixels.

No scoring labels. All action pairs with every other history of the current parent.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.score import top_four
from experiments.E4_68G_relations.mapped import same_fold, inputs, setup, prior, f
from .model import ARMS, Evidence


def match(ids, penalty, valid, energy, n):
    """Nearest same-slot negative control without replacement, validity first."""
    result = np.empty_like(ids)
    for h, row in enumerate(ids):
        for a, chosen in enumerate(row):
            for k, index in enumerate(chosen):
                candidates = index//n*n + np.arange(n)
                ok = valid[h, candidates] == valid[h, index]
                dist = (np.abs(penalty[h, a, candidates]-penalty[h, a, index])
                        + np.abs(energy[h, candidates]-energy[h, index]))
                dist[np.isin(candidates, np.r_[chosen, result[h, a, :k]])] = np.inf
                best = np.lexsort((candidates, dist, ~ok | ~np.isfinite(dist)))
                pool = best[np.isfinite(dist[best])]
                f.check(len(pool) > 0, 'control pool')
                result[h, a, k] = candidates[pool[0]]
    return result


def edit(model, s, v, ds, dv, index):
    """Exact O(4) replacement via partition statistics per target and source action.

    s, v are [B, target action, slot]. index is [B, anchor action, 4].
    """
    def gather(x):
        return x[:, :, None, :].expand(-1, -1, index.size(1), -1).gather(
            3, index[:, None, :, :].expand(-1, x.size(1), -1, -1))

    s, v, ds, dv = [x.double() for x in (s, v, ds, dv)]
    q = s.softmax(-1)
    q0, v0, v1 = gather(q), gather(v), gather(dv)
    q1 = q0 * (gather(ds) - gather(s)).exp()
    mass = q0.sum(-1)
    if model.design.marginal:
        a = (q * v.sigmoid()).sum(-1, keepdim=True)
        b = (q * (-v).sigmoid()).sum(-1, keepdim=True)
    else:
        a = (q*v).sum(-1, keepdim=True)
        b = (q*v.square()).sum(-1, keepdim=True)

    def combine(x, y, z):
        if model.design.marginal:
            return x.log()-y.log()
        avg = x/z
        w = model.pool.weight[0].double()
        return w[0]*avg + w[1]*(y/z-avg.square())

    def replace(qn, vn):
        if model.design.marginal:
            x = a + (qn*vn.sigmoid() - q0*v0.sigmoid()).sum(-1)
            y = b + (qn*(-vn).sigmoid() - q0*(-v0).sigmoid()).sum(-1)
        else:
            x = a + (qn*vn-q0*v0).sum(-1)
            y = b + (qn*vn.square()-q0*v0.square()).sum(-1)
        return combine(x, y, 1+(qn-q0).sum(-1)) - combine(a, b, 1)

    return torch.stack((mass, replace(q0, v1), replace(q1, v0), replace(q1, v1)), -1)


def load(path, meta, device, mode, seed, fold):
    train, test = f.fold_ids(fold)
    name = f'{mode}_{seed}_{fold}.pt'
    f.check(f.sha(path/name) == meta['files'][name], 'weight hash')
    p = torch.load(path/name, map_location='cpu', weights_only=True)
    f.check(p['train'] == train.tolist() and p['test'] == test.tolist()
            and (p['mode'], p['seed'], p['fold']) == (mode, seed, fold), 'weight scope')
    net = Evidence(ARMS[mode])
    net.load_state_dict(p['state'])
    return net.eval().to(device)


@torch.no_grad()
def main(out, prep, cap, mapper, mapped, fit):
    device = setup()
    info = inputs(prep, cap)
    meta = json.loads((fit/'done.json').read_bytes())
    pin = json.loads((mapper/'done.json').read_bytes())
    f.check(f.sha(mapper/'done.json') == meta['transport'] and
            meta['public'] == info['public'] and meta['capture'] == f.sha(cap/'done.json'),
            'matched inputs')
    with np.load(prep/'public.npz') as x:
        g = prior(x['z'], x['valid'], x['k'], x['action'])
        common = (*f.geometry(*f.arrays(x, device)), torch.as_tensor(g, dtype=torch.float32, device=device))
        valid = x['valid'][:, list(f.TAPS)].reshape(39, -1)
    bank = f.hidden(cap, info['index'], device)
    files = {}
    modes = [m for m in meta['modes'] if ARMS[m].content != 'geometry']
    donors = np.array([np.arange(39).reshape(13, 3).take((np.arange(3)+k)%3, axis=1).ravel()
                       for k in (1, 2)])
    energy = np.stack([torch.stack([(bank[h]-bank[j]).square().mean(-1).sqrt().flatten()
                                    for h, j in enumerate(ids)]).cpu().numpy() for ids in donors])
    penalty = common[2].cpu().numpy()
    for mode in modes:
        f.check(f.sha(fit/(mode+'.npz')) == meta['files'][mode+'.npz'], 'forecast')
        with np.load(fit/(mode+'.npz')) as x:
            ids = top_four(x['site'])
        controls = np.stack([match(ids, penalty, valid, e, f.N) for e in energy])
        quality = np.zeros((2, 39, 34, 4, 4))
        h, a = np.indices(ids.shape[:2])
        for d, c in enumerate(controls):
            expand = (h[..., None], a[..., None])
            quality[d] = np.stack([energy[d, h[..., None], ids], energy[d, h[..., None], c],
                                   np.abs(penalty[(*expand, ids)]-penalty[(*expand, c)]),
                                   valid[h[..., None], ids] != valid[h[..., None], c]], -1)
        edits = np.full((3, 2, 39, 34, 34, 2, 4), np.nan)
        logits = np.full((3, 39, 34), np.nan)
        full = np.full((3, 2, 39, 34), np.nan)
        for fold in range(4):
            _, row = f.fold_ids(fold)
            edges = same_fold(mapper, pin, 'hy', fold, device)
            subset = tuple(x[row] for x in (*common, *edges))
            for i, seed in enumerate(f.SEEDS):
                net = load(fit, meta, device, mode, seed, fold)
                p = fit/f'{mode}_{seed}.npz'
                f.check(f.sha(p) == meta['files'][p.name], 'seed hash')
                r, s, _, _, _, _, v, _ = net(bank[row], subset)
                with np.load(p) as z:
                    f.check(np.allclose(r.sigmoid().cpu().numpy(), z['risk'][row], atol=2e-6, rtol=0)
                            and np.allclose(s.cpu().numpy(), z['site'][row].reshape(s.shape),
                                            atol=2e-6, rtol=0), 'replay')
                logits[i, row] = r.cpu().numpy()
                for d, donor in enumerate(donors):
                    # Donor taps at receiver addresses. Geometry, transport and actions fixed.
                    dr, ds, _, _, _, _, dv, _ = net(bank[donor[row]], subset)
                    full[i, d, row] = (dr-r).cpu().numpy()
                    for k, choice in enumerate((ids, controls[d])):
                        idx = torch.as_tensor(choice[row], device=device)
                        edits[i, d, row, :, :, k] = edit(
                            net, s.flatten(2), v, ds.flatten(2), dv, idx).cpu().numpy()
        f.write(out, mode, dict(ids=ids, controls=controls, quality=quality, donors=donors,
                                logits=logits, edits=edits, full=full), files)
        print('exchanged', mode, flush=True)
    with (out/'done.json').open('x') as stream:
        json.dump(dict(modes=modes, files=files, seeds=f.SEEDS, fit=f.sha(fit/'done.json'),
                       public=info['public'], transport=meta['transport'], peak=torch.cuda.max_memory_allocated(),
                       reserved=torch.cuda.max_memory_reserved()), stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
