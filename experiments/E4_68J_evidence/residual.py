"""J4. A frozen, same-fold reader and a conditional motion residual.

The base correction is never refit here. Neither sibling history nor scoring data
enters a prediction, except the explicitly named negative interventions.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68G_relations.mapped import same_fold, inputs, setup, prior, f
from experiments.E4_68G_relations.frozen import checkpoint
from experiments.E4_68H5_update.motion import solve
from .evaluate import check, digest, frozen, G4, PUBLIC, TARGET
from .model import Evidence, ARMS
from .relation import references

LEARN = ('local', 'paired', 'displaced', 'average', 'distance', 'geometry')
EDIT = ('next', 'previous', 'offset')


def condition(score, value, motion):
    """Peak times the normalized covariance. No motion and constant votes yield zero."""
    q = score.double().softmax(-1)
    u = value.double()
    m = motion.double()
    base = q.unsqueeze(-2) @ u
    weighted = q.unsqueeze(-2) * m
    mass = weighted.sum(-1, keepdim=True)
    conditional = weighted @ u / torch.where(mass > 0., mass, torch.ones_like(mass))
    peak = m.amax(-1, keepdim=True)
    return (peak * (conditional - base)).flatten(-2), (peak * base).flatten(-2)


def design(score, latent, motion, penalty, observed):
    """Latent is the HY-only gated pair, without direct geometric features."""
    local, avg = condition(score, latent, motion)
    rolled, _ = condition(score, latent.roll(latent.size(-2)//2, -2), motion)
    geo, _ = condition(penalty, observed, motion)
    biased, _ = condition(penalty, latent, motion)
    rows = dict(local=local, paired=local+avg, displaced=rolled, average=avg, distance=biased,
                geometry=geo, offset=rolled)
    for name, step in [('next', -1), ('previous', 1)]:
        # Keep the receiving soft proposal fixed, shift only the paired content.
        # Action and last view are identical in each three-row batch.
        rows[name] = condition(score, latent.roll(step, 0), motion)[0]
    return rows


def extract(net, bank, common, edges, motion, ref, held):
    build = []
    for start in range(0, 39, 3):
        sl = slice(start, start+3)
        sample = tuple(x[sl] for x in (*common, *edges))
        obs, act, penalty, when = sample[:4]
        check(torch.equal(act, act[:1].expand_as(act)), 'movement mismatch')
        out = net(bank[sl], sample)
        n = obs.size(2)
        if start in held:
            check(np.allclose(out[0].sigmoid().cpu().numpy(), ref[sl], atol=3e-6, rtol=0.),
                  'same-fold G4 forecast')
        hidden = net.combine(out[-1][:, -n:], act, 0.)
        measure = obs[:, -1, None].expand(-1, act.size(1), -1, -1)
        geometry = torch.cat([measure, when[:, :, -n:, None]], -1)
        rows = design(out[1][:, :, -1], hidden, motion[sl], penalty[:, :, -n:], geometry)
        build.append({k: x.cpu().numpy() for k, x in rows.items()})
    return {k: np.concatenate([v[k] for v in build]) for k in build[0]}


def corrections(folder):
    changes, _, _ = frozen(folder)
    fits = json.loads((folder/'fits.json').read_bytes())
    with np.load(folder/'features.npz') as z:
        center = z['center']
        full = np.concatenate((center, z['measured']), -1)
    result = {}
    for arm, key, x in [('center', 'free', center), ('paid', 'full', full)]:
        values = []
        for fold in range(4):
            coeff, = [np.array(v['coefficients']) for v in fits
                      if v['name'] == key and v['fold'] == fold]
            test = f.fold_ids(fold)[1]
            delta = x @ coeff
            check(np.allclose(delta[test], changes[arm][test], atol=1.e-12, rtol=0.),
                  'H5 held-out contribution')
            values.append(delta)
        result[arm] = values
    return result


@torch.no_grad()
def main(out, prep, target, cap, mapper, mapped, h5):
    device = setup()
    info = inputs(prep, cap)
    meta = json.loads((mapped/'done.json').read_bytes())
    pin = json.loads((mapper/'done.json').read_bytes())
    check(digest(mapped/'learned.npz') == G4 and digest(target) == TARGET and
          digest(mapper/'done.json') == meta['transport'] and
          meta['public'] == info['public'] == PUBLIC, 'editions')
    delta = corrections(h5)
    with np.load(prep/'public.npz') as x:
        g = prior(x['z'], x['valid'], x['k'], x['action'])
        common = (*f.geometry(*f.arrays(x, device)), torch.as_tensor(g, dtype=torch.float32, device=device))
        _, motion = references(x, device)
    bank = f.hidden(cap, info['index'], device)
    coef, outputs, counts = [], {}, np.zeros((3, 39), int)
    for fold in range(4):
        train, test = f.fold_ids(fold)
        edges = same_fold(mapper, pin, 'hy', fold, device)
        with np.load(target) as t:
            y = t['y'][train]
        for i, seed in enumerate(f.SEEDS):
            name = 'learned_'+str(seed)
            net, held = checkpoint(mapped, meta, name, seed, 'early', fold, device,
                                   lambda _: Evidence(ARMS['replay']))
            check(np.array_equal(test, held) and digest(mapped/(name+'.npz')) ==
                  meta['files'][name+'.npz'], 'G4 weights')
            with np.load(mapped/(name+'.npz')) as z:
                design_set = extract(net, bank, common, edges, motion, z['risk'], test)
            for stage in ('center', 'paid'):
                # Match H5 fitting offset (static geometry) instead of using a
                # potentially optimistic in-sample learned risk as the intercept.
                bias = g[train] + delta[stage][fold][train]
                for variant in LEARN:
                    x = design_set[variant]
                    beta, trace = solve(x[train], bias, y)
                    coef.append(dict(seed=seed, fold=fold, stage=stage, variant=variant,
                                     beta=beta.tolist(), trace=trace))
                    for key in ([variant, *EDIT] if variant == 'local' else [variant]):
                        dest = stage+'_'+key
                        if dest not in outputs:
                            outputs[dest] = np.full((3, 39, 34), np.nan)
                        outputs[dest][i, test] = design_set[key][test] @ beta
            counts[i, test] += 1
            print('fitted', fold, seed, flush=True)
    check((counts == 1).all(), 'OOF')
    files = {}
    f.write(out, 'deltas', outputs, files)
    with (out/'fits.json').open('x') as fp:
        json.dump(coef, fp, allow_nan=False)
    with (out/'done.json').open('x') as fp:
        json.dump(dict(seeds=f.SEEDS, public=PUBLIC, g4=G4, target=TARGET,
                       mapped=digest(mapped/'done.json'), h5=digest(h5/'done.json'),
                       deltas=files['deltas.npz'], fits=digest(out/'fits.json'),
                       trained=LEARN, edits=EDIT, count=len(coef),
                       peak=torch.cuda.max_memory_allocated(),
                       reserved=torch.cuda.max_memory_reserved()), fp, indent=2)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
