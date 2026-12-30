"""K2. Train source selection and action-dependent joint probabilities. No held scoring."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch

from experiments.E4_68G_relations.mapped import f, setup
from experiments.E4_68J_evidence import evaluate as e
from experiments.E4_68J_evidence.proof import OWNERS
from .joint import association, marginal, law
from .readout import tilt, local_features, summarize, receipts, fixed_basis, basis


TRAIN = ('linked', 'geo', 'sever', 'roll', 'frozen', 'unpaired')


def read(folder, name, meta):
    path = folder/(name+'.npz')
    e.check(e.digest(path) == meta['files'][path.name], name)
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load_inputs(folder, target, owners, h5):
    info = json.loads((folder/'done.json').read_bytes())
    e.check(e.digest(owners/'owners.npz') == OWNERS and e.digest(target) == e.TARGET and
            info['public'] == e.PUBLIC and len(info['audit']) == 12 and
            all((r['risk'], r['site']) == (0., 0.) for r in info['audit']), 'editions')
    pub, book = (read(folder, k, info) for k in ('public', 'feedback'))
    e.check(e.digest(h5/'done.json') == e.UPDATE and e.digest(h5/'features.npz') ==
            json.loads((h5/'done.json').read_bytes())['features'], 'H5 bank')
    with np.load(h5/'features.npz') as q:
        signals = {k: q[k] for k in ('center', 'measured', 'center_velocity')}
    e.check(np.allclose(signals['center'][..., ::2], pub['motion'].max(-1), atol=1.e-7),
            'support order')
    return pub, book, signals, info


def train_arms(public, book, signals, parts, labels, train, test):
    fixed = fixed_basis(public)
    yf, ya = labels
    bf, trace = marginal(fixed[train], yf, False)
    pf = expit(fixed @ bf)
    e.check(np.array_equal(pf, pf[::3].repeat(3, axis=0)), 'stationary drift')
    logs = dict(stationary=[bf.tolist(), trace])
    outputs = dict(fixed=pf[test])
    unpaid, _ = receipts(public, book, False)
    paid, retained = receipts(public, book, True)
    c, p = signals['center'], signals['measured']
    stages = dict(pre=(np.zeros_like(p), unpaid), paid=(p, paid),
                  center_velocity=(signals['center_velocity'], paid))
    for mode in TRAIN:
        vector = parts[mode]
        before, after = [basis(fixed, c, z, state, vector) for z, state in list(stages.values())[:2]]
        # The same reader sees the evidence before and after purchase. Never mix siblings at test time.
        x, ctx = (np.concatenate((v[train], w[train])) for v, w in zip(before, after))
        target = np.concatenate([ya, ya])
        prior = np.concatenate([pf[train]]*2)
        truth = np.concatenate([yf, yf])
        ba, at = marginal(x, target, mode != 'unpaired')
        pa = expit(x @ ba)
        rho, rt = association(ctx, prior, pa, truth, target)
        logs[mode] = dict(active=ba.tolist(), active_log=at, association=rho.tolist(), log=rt)
        if mode == 'linked':
            constant, ct = association(ctx[..., :1], prior, pa, truth, target)
            logs['constant'] = [constant.tolist(), ct]
        for stage, (z, state) in stages.items():
            if stage == 'center_velocity' and mode != 'linked':
                continue
            xt, context = basis(fixed, c, z, state, vector)
            active = expit(xt[test] @ ba)
            eta = context[test] @ rho
            flag = mode if stage == 'paid' else mode+'_'+stage
            table = law(pf[test], active, eta)
            outputs[flag] = 1.-table[..., 0]
            if mode == 'linked':
                outputs[flag+'_table'] = table
                outputs[flag+'_eta'] = eta
                outputs[flag+'_active'] = active
                if stage == 'paid':
                    outputs['max'] = np.maximum(active, pf[test])
                    outputs['independent'] = 1.-(1.-active)*(1.-pf[test])
                    outputs['constant'] = 1.-law(pf[test], active, constant.item())[..., 0]
                    for edit in ('sever', 'roll', 'sibling', 'frozen'):
                        xe, ce = basis(fixed, c, z, state, parts[edit])
                        e.check(np.array_equal(ce, context), 'interaction changed')
                        outputs['edit_'+edit] = 1.-law(pf[test], expit(xe[test] @ ba), eta)[..., 0]
                    # Decompose the active logit into independently auditable terms.
                    cuts = [0, fixed.shape[-1], fixed.shape[-1]+8, fixed.shape[-1]+16,
                            fixed.shape[-1]+20, fixed.shape[-1]+20+state.shape[-1], len(ba)]
                    contributions = np.stack([xt[test, :, lo:hi] @ ba[lo:hi]
                                              for lo, hi in zip(cuts, cuts[1:])], -1)
                    e.check(np.allclose(expit(contributions.sum(-1)), active, rtol=0., atol=1.e-11),
                            'attribution identity')
                    outputs['terms'] = contributions
                    outputs['retained'] = retained[test]
    return outputs, logs


def main(out, folder, target, owners, h5):
    device = setup()
    pub, book, signals, info = load_inputs(folder, target, owners, h5)
    logs, files = {}, {}
    rows, count = {}, np.zeros((3, 39), int)
    avg = np.zeros((39, 34, 7800), np.float64)
    valid = torch.as_tensor(pub['valid'][:, None], device=device)
    for fold in range(4):
        train, test = f.fold_ids(fold)
        _, positive, _ = f.supervision(target, train, device)
        with np.load(owners/'owners.npz') as z:
            labels = [z[key][train, :, 1] < -.001 for key in ('fixed', 'active')]
        edges = {k: torch.as_tensor(v, device=device) for k, v in
                 read(folder, f'edges_{fold}', info).items() if k in ('lift', 'mass')}
        for i, seed in enumerate(f.SEEDS):
            fields = {k: torch.as_tensor(v, device=device) for k, v in
                      read(folder, f'field_{fold}_{seed}', info).items()}
            features = local_features(fields, edges, valid)
            base = fields['site']
            beta, trace = tilt(features, base, torch.as_tensor(train, device=device), positive)
            site = base + (features*beta.float()[None, None, :, None]).sum(2)
            e.check(torch.isfinite(site).all(), 'nonfinite proposals')
            avg[test] += site[test].cpu().numpy().astype(float)
            supplied = {k: summarize(site, features, k) for k in ('linked','sever','roll','sibling')}
            supplied['frozen'] = summarize(base, features, 'linked')
            supplied['geo'] = np.zeros_like(supplied['linked'])
            supplied['unpaired'] = supplied['linked']
            pred, fit = train_arms(pub, book, signals, supplied, labels, train, test)
            pred['ids'] = e.score.top_four(site[test].cpu().numpy())
            logs[f'{fold}_{seed}'] = dict(train=train.tolist(), test=test.tolist(), fits=fit,
                                          tilt=beta.tolist(), trace=trace)
            for k, values in pred.items():
                if k not in rows:
                    rows[k] = np.empty((3, 39, *values.shape[1:]), dtype=values.dtype)
                rows[k][i, test] = values
            count[i, test] += 1
            print('fit', fold, seed, 'tilt_loss', trace[0], trace[-1], flush=True)
    e.check((count == 1).all(), 'OOF')
    f.write(out, 'pred', rows, files)
    f.write(out, 'proposal', dict(site=(avg/3).astype(np.float32).reshape(39, 34, 5, 30, 52)), files)
    with (out/'fits.json').open('x') as stream:
        json.dump(logs, stream, allow_nan=False)
    files['fits.json'] = e.digest(out/'fits.json')
    e.seal(out, files=files, fields=e.digest(folder/'done.json'), public=e.PUBLIC,
           h5=e.UPDATE, owners=OWNERS, target=e.TARGET, modes=TRAIN, seeds=f.SEEDS,
           peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
