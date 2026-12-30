"""K4. Learn incremental log odds within each outer training split, leaving G4 intact."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
import torch

from experiments.E4_68H5_update.motion import solve
from experiments.E4_68J_evidence import evaluate as e
from .audit import FIELD
from .fit import load_inputs, setup, f, read
from .joint import marginal, association, law
from .readout import basis, fixed_basis, receipts, local_features, summarize

FIT = '9cb5379dc59b06ea0caf0698fb8dbd9ead2ca9f6da6255259f675f8dff59ebc4'
ARMS = ('source', 'calibrate', 'union_score', 'geo', 'roll', 'constant', 'unpaired', 'sever')


def partitions(fold):
    parents = np.arange(39)//3 % 4
    for held in range(4):
        mask = (parents != fold) & (parents != held)
        yield np.flatnonzero(mask), np.flatnonzero(parents == held)


def fit_extra(x, offset, y):
    flat = x.reshape(-1, x.shape[-1])
    trace = []

    def objective(beta):
        pred = offset.ravel()+flat @ beta
        loss = np.sum(np.logaddexp(0., pred)-y.ravel()*pred)+.5*(beta @ beta)
        trace.append(float(loss))
        return loss, flat.T @ (expit(pred)-y.ravel())+beta

    result = minimize(objective, np.zeros(flat.shape[1]), method='L-BFGS-B', jac=True,
                      options={'ftol':1.e-12, 'maxiter':200})
    e.check(result.success, result.message)
    return result.x, trace


def design(ref, pre, post, mode):
    terms = [np.ones_like(ref), ref]
    if mode == 'union_score':
        terms += [1.-post[..., 0]]
    elif mode != 'calibrate':
        # Only the three nonempty cells. State changes condition the belief update.
        terms += [post[..., i] for i in (1, 2, 3)]
        terms += [post[..., i]-pre[..., i] for i in (1, 2, 3)]
        terms += [ref*post[..., i] for i in (1, 2, 3)]
    return np.stack(terms, -1)


def build_bank(public, book, signals, localized, base_risk, outer, labels, at_train):
    """Reassemble inner predictions. No marginal or H5 coefficient sees its target parent.

    G4 itself was fitted on all the outer training parents, also those in an inner split.
    """
    fixed = fixed_basis(public)
    states = [receipts(public, book, flag)[0] for flag in (False, True)]
    c, p = signals['center'], signals['measured']
    raw = np.concatenate((c, p), -1)
    g = signals['offset']
    design_bank, probs, fits = {}, {}, []
    offset = np.full(g.shape, np.nan)
    source_y = np.full(g.shape, False)
    yf, ya = labels
    source_y[at_train] = yf | ya
    rows = np.full(39, -1, int)
    rows[at_train] = np.arange(len(at_train))
    for tr, tx in partitions(outer):
        ids = rows[tr]
        e.check((ids >= 0).all() and not np.intersect1d(tr//3, tx//3).size, 'fold crossing')
        df, _ = marginal(fixed[tr], yf[ids], False)
        motion, _ = solve(raw[tr], g[tr], source_y[tr])
        offset[tx] = logit(base_risk[tx].astype(float)) + raw[tx] @ motion
        prior = expit(fixed @ df)
        record = dict(train=tr.tolist(), pred=tx.tolist(), fixed=df.tolist(), h5=motion.tolist())
        for mode in ('source', 'roll', 'sever', 'geo', 'unpaired'):
            content = localized['source' if mode == 'unpaired' else mode]
            pair = [basis(fixed, c, z, stat, content) for z, stat in
                    zip((np.zeros_like(p), p), states)]
            x, ctx = (np.concatenate([row[k][tr] for row in pair]) for k in (0, 1))
            y = np.tile(ya[ids], (2, 1))
            a, _ = marginal(x, y, mode != 'unpaired')
            record[mode] = dict(active=a.tolist())
            for key in ([mode, 'constant'] if mode == 'source' else [mode]):
                width = 1 if key == 'constant' else ctx.shape[-1]
                b, _ = association(ctx[..., :width], np.tile(prior[tr], (2, 1)),
                                   expit(x @ a), np.tile(yf[ids], (2, 1)), y)
                record[mode][key+'_odds'] = b.tolist()
                pre, post = [law(prior[tx], expit(xt[tx] @ a), ct[tx, :, :width] @ b)
                             for xt, ct in pair]
                for name in ([key, 'calibrate', 'union_score'] if key == 'source' else [key]):
                    mat = design(offset[tx], pre, post, name)
                    if name not in design_bank:
                        design_bank[name] = np.full((39, 34, mat.shape[-1]), np.nan)
                        probs[name] = np.full(g.shape, np.nan)
                    design_bank[name][tx] = mat
                    probs[name][tx] = 1.-post[..., 0]
        fits.append(record)
    e.check(all(np.isfinite(x).all() for x in design_bank.values()), 'unfilled row')
    tx = np.flatnonzero(rows == -1)
    return design_bank, offset, probs, fits, tx, source_y


def fold_predictions(public, book, signals, localized, base_risk, outer, labels, at_train):
    design_bank, offset, probs, fits, tx, source_y = build_bank(
        public, book, signals, localized, base_risk, outer, labels, at_train)
    coef, pred = {}, {}
    for key in ARMS:
        x = design_bank[key]
        beta, trace = fit_extra(x[at_train], offset[at_train], source_y[at_train])
        coef[key] = dict(beta=beta.tolist(), trace=trace)
        pred[key] = expit(offset[tx]+x[tx] @ beta)
        if key == 'source':
            pred['terms'] = x[tx]*beta
    pred['prior'], pred['partner'] = expit(offset[tx]), probs['source'][tx]
    return pred, dict(coef=coef, nested=fits)


def train(out, folder, target, owners, h5, fit, learner):
    e.check(e.digest(folder/'done.json') == FIELD and e.digest(fit/'done.json') == FIT,
            'K1/K2 receipts')
    device = setup()
    pub, book, signals, info = load_inputs(folder, target, owners, h5)
    with np.load(h5/'features.npz') as q:
        signals['offset'] = q['offset']
    ref = json.loads((fit/'done.json').read_bytes())
    orig = read(fit, 'pred', ref)['frozen']
    delta, _, _ = e.frozen(h5)
    valid = torch.as_tensor(pub['valid'][:, None], device=device)
    logs, files, records = {}, {}, {}
    count = np.zeros((3, 39), int)
    for fold in range(4):
        train, test = f.fold_ids(fold)
        with np.load(owners/'owners.npz') as z:
            labels = [z[k][train, :, 1] < -.001 for k in ('fixed','active')]
        edges = {k:torch.as_tensor(v, device=device) for k, v in
                 read(folder, f'edges_{fold}', info).items() if k in ('lift','mass')}
        for i, seed in enumerate(f.SEEDS):
            fields = read(folder, f'field_{fold}_{seed}', info)
            gpu = {k:torch.as_tensor(v, device=device) for k, v in fields.items()}
            x = local_features(gpu, edges, valid)
            data = {k:summarize(gpu['site'], x, k) for k in ('source','roll','sever')}
            data['geo'] = np.zeros_like(data['source'])
            pred, record = learner(pub, book, signals, data, fields['risk'], fold, labels, train)
            expected = e.update(fields['risk'][test], delta['paid'][test])
            diff = float(np.max(np.abs(pred['prior']-expected)))
            drift = float(np.max(np.abs(pred['partner']-orig[i,test])))
            print(fold, seed, diff, drift, flush=True)
            e.check(diff < 1.e-9 and drift < 1.e-9, 'nested to full replay')
            count[i,test] += 1
            for key, v in pred.items():
                if key not in records:
                    records[key] = np.full((3, 39, *v.shape[1:]), np.nan)
                records[key][i,test] = v
            logs[f'{fold}_{seed}'] = dict(drift=drift, diff=diff, **record)
    e.check((count == 1).all(), 'fold completeness')
    f.write(out, 'pred', records, files)
    with (out/'fits.json').open('x') as fp:
        json.dump(logs, fp, allow_nan=False)
    files['fits.json'] = e.digest(out/'fits.json')
    return records, files, logs


def main(out, folder, target, owners, h5, fit):
    _, files, _ = train(out, folder, target, owners, h5, fit, fold_predictions)
    e.seal(out, files=files, fields=FIELD, fit=FIT, h5=e.UPDATE, arms=ARMS, seeds=f.SEEDS,
           peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
