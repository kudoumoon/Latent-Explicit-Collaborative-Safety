"""L1. Private post-seal attribution of frame-48 readout fields on F3 train.

python -B -m experiments.E4_68L_evidence.trace OUT ROOT PREP CAP TARGET G4 H5 FIELD FIT DISPUTE
Only done.json is public. Swaps change contextualized fields, never the HY bank,
the physical scene, the ticket receipts or the recorded labels.
"""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit, softmax
import torch

from experiments.E4_68F_relations.exchange import Pack, samples
from experiments.E4_68G_relations.frozen import checkpoint, common_inputs
from experiments.E4_68G_relations.mapped import f, inputs, setup
from experiments.E4_68G_relations.surface_swap import CONTRASTS, validate_cases
from experiments.E4_68J_evidence import evaluate as e
from experiments.E4_68K_relations.joint import law
from experiments.E4_68K_relations.ledger import Ledger, SEEDS
from experiments.E4_68K_relations.packet import DISPUTE, loaded

EDITS = ('content', 'site', 'joint')
PATHS = ('i8', 'k2', 'both')
LEVELS = [*map(str, SEEDS), 'mean']


def replace(fields, ids, mode):
    """Axes seed, receiving history, action, address. Same action in both histories."""
    f.check(mode in EDITS and len(ids) and len(np.unique(ids)) == len(ids)
            and np.all((ids >= 0) & (ids < f.N)), 'frame-48 edit')
    output = fields.copy()
    for key in ('site', 'vote', 'pair'):
        if (key == 'site' and mode == 'content') or (key != 'site' and mode == 'site'):
            continue
        v = fields[key]
        f.check(v.shape[1] == 2 and v.shape[-1] == 5*f.N, 'two-history grid')
        x = output[key] = v.copy()
        x[..., 4*f.N+ids] = v[:, ::-1, ..., 4*f.N+ids]
    return output


def read(fields, lift, mass, valid, pool, beta):
    """Reconstruct the two local terms. Preserve receiver link mass and validity."""
    q = softmax(fields['site'], axis=-1)
    vote = fields['vote']
    mu = (q*vote).sum(-1)
    var = (q*(vote-mu[..., None])**2).sum(-1)
    event = pool[:, 0, None, None]*mu + pool[:, 1, None, None]*var
    raw = lift[None]*q[..., None, :]
    norm = raw.sum(-1, keepdims=True)
    w = np.divide(raw, norm, out=np.zeros_like(raw), where=norm > 0)
    w *= lift.max(-1, keepdims=True)[None]
    x = np.stack(np.broadcast_arrays(np.tanh(vote), np.log1p(fields['pair']), mass, valid), -2)
    local = ((w @ x.swapaxes(-1, -2))*beta[:, None, None]).sum((-1, -2))
    return event, local, q, w


def stack(x):
    return np.concatenate([x, x.mean(0, keepdims=True)])


def policy(g, k, delta, guard, beta):
    """Ensemble I8 applies H5 after averaging G4. K5 averages seed predictions."""
    raw = stack(g)
    raw[-1] = raw[-1].astype(np.float32)
    i = expit(logit(raw)+delta)
    partner = stack(k)
    floor = guard & (raw >= .5)
    b0, b1, b2 = beta.T
    z = (b0[:, None, None] + b1[:, None, None]*(logit(g)+delta)
         + b2[:, None, None]*logit(k))
    f.check(np.isfinite(z).all(), 'nonfinite disagreement')
    conditional = stack(expit(z))
    alarm = (i >= .5) | floor
    eligible = ~alarm & (partner >= .5)
    add = eligible & (conditional >= .5)
    return dict(g4=raw, i8=i, k2=partner, floor=floor, original=alarm, eligible=eligible,
                conditional=conditional, add=add, warning=alarm | add)


def paths(g, k, alt_g, alt_k, delta, guard, beta):
    return {name: policy(g if name == 'k2' else alt_g, k if name == 'i8' else alt_k,
                         delta, guard, beta) for name in PATHS}


def audit(old, snapshot, ix):
    for name, key in [('i8', 'I8_risk'), ('k2', 'partner'), ('original', 'I8_alarm'),
                      ('floor', 'floor'), ('warning', 'scores_positive_alarm')]:
        expected = snapshot[key][(slice(None), *ix)]
        value = old[name]
        same = (np.array_equal if value.dtype == bool else
                lambda a, b: np.allclose(a, b, rtol=0., atol=1.e-9))
        f.check(same(value, expected), 'K5 replay '+name)
    scope = snapshot['scope'][(slice(None), *ix)] & ~old['original']
    f.check(np.array_equal(old['eligible'], scope) and np.allclose(
        old['conditional'][scope], snapshot['scores_positive_risk'][(slice(None), *ix)][scope],
        rtol=0., atol=1.e-9), 'K5 conditional')


def terms(ledger, fold, g4, meta, coeff):
    ledger._cache(fold)
    params, weights, adjudicator = [], [], []
    for seed in SEEDS:
        net, test = checkpoint(g4, meta, f'learned_{seed}', seed, 'early', fold, 'cpu')
        f.check(test.tolist() == list(ledger.rows), 'crossed fold')
        key = f'{fold}_{seed}'
        params.append(ledger.fits[key]['fits']['frozen'])
        weights.append(net.pool.weight.detach().numpy()[0].astype(float))
        adjudicator.append(coeff[key]['coef']['scores']['beta'])
    return (np.asarray(weights), np.array([v['active'] for v in params]),
            np.array([v['association'] for v in params]), np.array(adjudicator))


def pair(ledger, params, offsets, guard, case):
    parent, h, k, d, stable, masks, energy, bias, valid = case
    pool, beta, association, judge = params
    hist = [h, k]
    acts = [d, *stable]
    ix = np.ix_(hist, acts)
    sub = np.ix_([ledger.rows[r] for r in hist], acts)
    fields = {key: np.stack([z[key][sub] for z in ledger.fields]).astype(float)
              for key in ('site', 'vote', 'pair', 'risk')}
    edge = ledger.edge
    args = (edge['lift'][sub].astype(float), edge['mass'][sub[0]], ledger.public['valid'][ix[0]],
            pool, beta[:, -16:].reshape(3, 4, 4))
    event, local, q, w = read(fields, *args)
    x, ctx = ledger.state['paid']
    context = np.einsum('haj,sj->sha', x[ix], beta[:, :-16])
    eta = np.einsum('haj,sj->sha', ctx[ix], association)
    fixed = ledger.pred['fixed'][(slice(None), *ix)]
    orig = ledger.pred['frozen'][(slice(None), *ix)]
    active = expit(context+local)
    rebuilt = 1.-law(fixed, active, eta)[..., 0]
    error = float(np.abs(rebuilt-orig).max())
    f.check(error < 1.e-5, 'K2 drift')
    g = fields['risk']
    config = offsets[ix], guard[ix], judge
    old = policy(g, orig, *config)
    for name, ids in masks.items():
        address = 4*f.N+ids
        evidence = dict(q=stack(q[..., address].sum(-1)),
                        w=stack(w[..., address].sum(-1)))
        for edit in EDITS:
            changed = replace(fields, ids, edit)
            ev, loc, aq, aw = read(changed, *args)
            dg, dk = ev-event, loc-local
            # Anchor at the archived scores. A null intervention must preserve them.
            alt_g = expit(logit(g)+dg)
            alt_k = orig+((1.-law(fixed, expit(context+loc), eta)[..., 0])-rebuilt)
            p = paths(g, orig, alt_g, alt_k, *config)
            now = p['both']
            drops = dict(event=stack(-dg), local=stack(-dk),
                         i8=old['i8']-now['i8'], k2=old['k2']-now['k2'])
            for route, item in p.items():
                drops['warning_'+route] = old['warning'].astype(int)-item['warning']
            for key in ('original', 'eligible', 'floor', 'add'):
                drops[key] = old[key].astype(int)-now[key]
            yield dict(parent=int(parent)+1, h=int(h), k=int(k), actions=list(map(int, acts)),
                       mask=name, edit=edit, patches=ids.tolist(), energy=float(energy[ids].mean()),
                       bias=float(bias[ids].mean()), valid=float(valid[ids].mean()), drift=error,
                       old=old, new=p, drops=drops, mass=evidence,
                       after_q=stack(aq[..., address].sum(-1)),
                       after_w=stack(aw[..., address].sum(-1)))


def describe(values, parents):
    """Rows are pairs. Columns are individual seeds and the ensemble."""
    groups = sorted(set(parents))
    means = np.stack([values[np.asarray(parents) == g].mean(0) for g in groups])
    return dict(n=len(values), positive=(values > 0).sum(0).tolist(),
                negative=(values < 0).sum(0).tolist(), tie=(values == 0).sum(0).tolist(),
                mean=values.mean(0).tolist(), mean_abs=np.abs(values).mean(0).tolist(),
                macro=means.mean(0).tolist(), parents=groups, by_parent=means.tolist())


def effect(drop, stable):
    diff = drop[:, 0]-drop[:, 1]
    return diff[:, 0]-diff[:, 1] if stable else diff[:, 0]


def report(rows, roster):
    summary = {}
    for edit in EDITS:
        table = {(r['h'], r['k'], r['actions'][0], r['mask']): r
                 for r in rows if r['edit'] == edit}
        f.check(len(table) == len(roster) and set(table) == set(roster), 'case roster')
        results = summary[edit] = {}
        for left, right, count, did_count in CONTRASTS:
            keys = [k[:-1] for k in table if k[-1] == left]
            a, b = [[table[(*k, name)] for k in keys] for name in (left, right)]
            f.check(len(a) == count and sum(len(r['actions']) == 2 for r in a) == did_count,
                    'physical denominator')
            for name, subset in ((left, a), (right, b)):
                totals = results[name] = {}
                for field in ('q', 'w'):
                    mass = np.stack([r['mass'][field][:, :, 0] for r in subset])
                    totals[field] = dict(mean=mass.mean((0, 2)).tolist(),
                                         zero=(mass == 0).sum((0, 2)).tolist())
                for key in a[0]['drops']:
                    v = np.stack([r['drops'][key][:, :, 0] for r in subset])
                    totals[key] = dict(drop=v[:, :, 0].mean(0).tolist(),
                                       rise=(-v[:, :, 1]).mean(0).tolist(),
                                       changed=(v != 0).sum((0, 2)).tolist())
            diff = results[left+'_vs_'+right] = {}
            for stable in (False, True):
                use = [(r, s) for r, s in zip(a, b) if not stable or len(r['actions']) == 2]
                parents = [r['parent'] for r, _ in use]
                stats = diff['selective' if stable else 'paired'] = {}
                for key in a[0]['drops']:
                    values = np.stack([effect(r['drops'][key], stable)-effect(s['drops'][key], stable)
                                       for r, s in use])
                    stats[key] = describe(values, parents)
    return summary


@torch.no_grad()
def main(out, root, prep, cap, target, g4, h5, field, fit, dispute):
    device = setup()
    info = inputs(prep, cap)
    pins = {name: e.digest(path/'done.json') for name, path in
            dict(prep=prep, cap=cap, g4=g4, h5=h5, field=field, fit=fit, dispute=dispute).items()}
    pins.update(target=e.digest(target), root=e.digest(root/'SHA256SUMS'), script=e.digest(Path(__file__)))
    field_meta, meta, dm = [json.loads((p/'done.json').read_bytes()) for p in (field, g4, dispute)]
    f.check(pins['target'] == e.TARGET and pins['dispute'] == DISPUTE and
            field_meta['mapped'] == pins['g4'] and field_meta['capture'] == pins['cap'] and
            e.digest(g4/'learned.npz') == e.G4 and
            e.digest(dispute/'fits.json') == dm['files']['fits.json'], 'frozen pins')
    snapshot = loaded(dispute/'snapshot.npz', dm, 'snapshot')
    coeff = json.loads((dispute/'fits.json').read_bytes())
    ledger = Ledger(field, fit, h5)
    offsets = e.frozen(h5)[0]['paid']
    action, guard = e.geometry(prep/'public.npz')
    common, command = common_inputs(prep, device)
    f.check(np.array_equal(action, command) and np.array_equal(action, ledger.public['action']),
            'action order')
    bank = f.hidden(cap, info['index'], device)
    with np.load(target) as data:
        y = data['y']
    cases = list(samples(Pack(root), y, action, common, bank))
    roster = validate_cases(cases, y, action)
    rows = []
    file = out/'trace.jsonl.gz'
    with open(file, 'xb', opener=lambda path, flags: os.open(path, flags, 0o600)) as stream, \
            gzip.GzipFile(fileobj=stream, mode='wb', mtime=0) as fp:
        for fold in range(4):
            params = terms(ledger, fold, g4, meta, coeff)
            ix = np.ix_(list(ledger.rows), np.arange(34))
            old = policy(np.stack([z['risk'] for z in ledger.fields]).astype(float),
                         ledger.pred['frozen'][(slice(None), *ix)], offsets[ix], guard[ix], params[-1])
            audit(old, snapshot, ix)
            for case in cases:
                if case[0] % 4 != fold:
                    continue
                for row in pair(ledger, params, offsets, guard, case):
                    fp.write((json.dumps(row, default=lambda x: x.tolist(), allow_nan=False)+'\n').encode())
                    rows.append(row)
            print('fold', fold, 'rows', len(rows), flush=True)
    f.check(len(rows) == len(roster)*len(EDITS), 'intervention coverage')
    e.seal(out, files={file.name:e.digest(file)}, inputs=pins, levels=LEVELS, rows=len(rows),
           audit_actions=1326, max_k2_drift=max(r['drift'] for r in rows),
           peak=torch.cuda.max_memory_allocated(), results=report(rows, roster),
           scope='F3 train, learned fields at 48 only. No raw HY edits or execution. '
                 'Scoring masks only. Effects are original minus edited, dangerous history '
                 'minus legal, minus stable action for selective, then left minus right. '
                 'Event and local are logits averaged across seeds. Warning columns '
                 'recompute gates. Conditional scores outside eligibility are unused. '
                 'Mass is summed over edited sites before intervention, w by half/sign. '
                 'Changes count two directions per pair, including repeated recipients.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
