"""J3 F3 train. Seal two-source forecasts before evaluating owner labels.

python -m experiments.E4_68J_evidence.proof OUT PREP TARGET MAPPED H5 OWNERS FIT EVAL
"""
import json
from pathlib import Path
import re
import sys

import numpy as np

from . import evaluate as e
from .attribution import changes, detail
from .owners import states
from .evaluate import check, digest, save, score, seal, warnings

OWNERS = '2c2829d883202cf9dfa9a36ea5c2161eef5e3804f576d5a9695953866ea6329b'
KEYS = ('risk', 'fixed', 'active', 'unpaired', 'swapped')
VARIANTS = [*map(str, e.SEEDS), 'mean']


def increment(folder, full, base):
    """Last eight features of the same full fold fit. No centre term is added."""
    with np.load(folder/'features.npz') as data:
        paid = data['measured']
    delta = np.empty_like(full)
    for row in json.loads((folder/'fits.json').read_bytes()):
        if row['name'] == 'full':
            ids = np.arange(len(paid))//3 % 4 == row['fold']
            delta[ids] = paid[ids] @ np.array(row['coefficients'][8:])
    with np.load(folder/'pred.npz') as data:
        check(np.allclose(e.update(base, full-delta), data['before'], atol=1.e-11, rtol=0.)
              and np.allclose(e.update(data['before'], delta), data['measured'],
                              atol=1.e-11, rtol=0.), 'full fit decomposition')
    return delta


def combine(rows, delta, support):
    """Max per seed, then probability mean. No component is taken from a sibling."""
    outputs = []
    for row in rows:
        check(np.array_equal(row['risk'], np.maximum(row['fixed'], row['active'])), 'seed max')
        active_paid = e.update(row['active'], delta)
        outputs.append(dict(**row, active_paid=active_paid, paid=np.maximum(row['fixed'], active_paid)))
    mean = {k: np.mean([x[k] for x in outputs], axis=0, dtype=float).astype(np.float32)
            for k in outputs[0]}
    for x in [*outputs, mean]:
        x['guard'] = (x['paid'] >= .5) | ((x['risk'] >= .5) & support)
    return [*outputs, mean]


def forecasts(folder, meta, mode, delta, support):
    def load(name):
        path = folder/(name+'.npz')
        check(digest(path) == meta['files'][path.name], 'J3 hash')
        with np.load(path) as data:
            x = {k: data[k] for k in KEYS}
        check(all(v.shape == score.SHAPE and v.dtype.kind == 'f' and
                  ((v >= 0.) & (v <= 1.)).all() for v in x.values()), 'probabilities')
        return x

    rows = combine([load(f'{mode}_{s}') for s in e.SEEDS], delta, support)
    for x in rows:
        check(np.allclose(x['fixed'], x['fixed'][::3].repeat(3, 0), atol=1.e-6, rtol=0.),
              'fixed score varied across histories')
    avg = load(mode)
    check(all(np.array_equal(avg[k], rows[-1][k]) for k in KEYS), 'J3 ensemble')
    return rows


def strata(fixed, active, contact):
    return dict(fixed_only=fixed & ~active, active_only=active & ~fixed,
                both=fixed & active, contact=contact, free=~(fixed | active | contact))


def confusion(x, groups, paid=False):
    f = x['fixed'] >= .5
    a = x['active_paid' if paid else 'active'] >= .5
    alarm = x['paid' if paid else 'risk'] >= .5
    # A mean of per-seed maxima can warn even if neither component mean warns.
    check(not ((a | f) & ~alarm).any(), 'head ordering')
    return {name: dict(n=int(m.sum()), fixed_only=int((m & f & ~a).sum()),
                       active_only=int((m & a & ~f).sum()), both=int((m & a & f).sum()),
                       mixed=int((m & alarm & ~a & ~f).sum()), missed=int((m & ~alarm).sum()))
            for name, m in groups.items()}


def flips(alarm, ref, groups):
    return {k: [int((m & alarm & ~ref).sum()), int((m & ~alarm & ref).sum())]
            for k, m in groups.items()}


def contribution(original, edited, pairs):
    """Signed change of the dangerous-minus-legal margin at paired addresses."""
    (h, j, a), (i, k, t, b), (u, w) = pairs
    delta = original.astype(float) - edited
    swap = delta[h, a] - delta[j, a]
    flip = delta[i, t] - delta[k, t]
    stable = delta[i, b] - delta[k, b]
    return dict(swap=detail(swap), original=detail(swap[a == 0]), changed=detail(flip),
                stable=detail(stable), did=detail(flip-stable),
                legal_pair_abs=float(np.abs(delta[u, 0]-delta[w, 0]).mean()))


def donor_effect(original, swapped, pairs):
    """One directed edit per unordered sibling pair. Never assume a reciprocal swap."""
    def effect(h, j, a):
        forward = (h+1) % 3 == j % 3
        return np.where(forward, original[h, a]-swapped[h, a], swapped[j, a]-original[j, a])

    (h, j, a), (i, k, t, b), _ = pairs
    return dict(toward_donor=detail(effect(h, j, a)), original=detail(effect(h, j, a)[a == 0]),
                did=detail(effect(i, k, t)-effect(i, k, b)))


def metrics(p, alarm, y, contact, actions, focus):
    p = p.astype(float)
    cmp = score.comparisons(actions, y, contact, p)
    stable = y.reshape(13, 3, 34).all(1).repeat(3, 0)
    return dict(**warnings(alarm, y, contact), brier=float(np.mean((p-y)**2)),
                stable_miss=int((stable & ~alarm).sum()), dynamic_miss=int((y & ~stable & ~alarm).sum()),
                original=warnings(alarm[:, 0], y[:, 0], contact[:, 0]),
                original_brier=float(np.mean((p[:, 0]-y[:, 0])**2)),
                common_alerts=int((alarm & focus).sum()), swap=cmp['swap'], alt=cmp['alt'],
                did=cmp['did'], logit_did=cmp['logit']['did'])


def summarize(x, g4, groups, y, contact, action, focus, pairs):
    raw = x['risk'] >= .5
    rows = {}
    for name in ('risk', 'unpaired', 'swapped', 'paid', 'guard'):
        p = x['paid' if name == 'guard' else name]
        alarm = x['guard'] if name == 'guard' else p >= .5
        r = metrics(p, alarm, y, contact, action, focus)
        if name != 'risk':
            r['vs_native'] = flips(alarm, raw, groups)
        if name in ('risk', 'paid', 'guard'):
            ref = g4['native' if name == 'risk' else 'paid'][1]
            r['vs_g4'] = flips(alarm, ref, groups)
            r['parents'] = e.transitions(alarm, ref, y, contact)
        rows[name] = r
    rows['unpaired']['native_minus_edit'] = contribution(x['risk'], x['unpaired'], pairs)
    rows['swapped']['directed'] = donor_effect(x['risk'].astype(float), x['swapped'], pairs)
    rows['heads'] = confusion(x, groups)
    rows['paid_heads'] = confusion(x, groups, True)
    rows['fixed_vs_active_only'] = flips(raw, x['active'] >= .5, groups)
    rows['paid_fixed_vs_active_only'] = flips(x['paid'] >= .5, x['active_paid'] >= .5, groups)
    rows['guard_vs_paid'] = flips(x['guard'], x['paid'] >= .5, groups)
    removed = (x['active'] >= .5) & (x['active_paid'] < .5)
    rows['active_withdrawals'] = {
        k: dict(n=int((m & removed).sum()), fixed_warns=int((m & removed & (x['fixed'] >= .5)).sum()),
                paid_warns=int((m & removed & (x['paid'] >= .5)).sum()),
                guard_warns=int((m & removed & x['guard']).sum())) for k, m in groups.items()}
    return rows


def main(out, prep, target, mapped, h5, owners, fit, evaluation):
    public = prep/'public.npz'
    check(digest(public) == e.PUBLIC and digest(mapped/'learned.npz') == e.G4, 'public and G4')
    action, support = e.geometry(public)
    motion, base, hit = e.frozen(h5)
    delta = increment(h5, motion['paid'], base['g4'])
    meta = json.loads((fit/'done.json').read_bytes())
    modes = meta['modes']
    check(meta['owners'] == OWNERS and meta['seeds'] == e.SEEDS and modes and len(set(modes)) == len(modes)
          and all(re.fullmatch('[A-Za-z0-9_-]+', key) for key in modes), 'J3 roster')
    g = json.loads((mapped/'done.json').read_bytes())
    g4 = e.forecasts(mapped, g['files'], 'learned', motion, support)
    check(np.array_equal(g4['mean'][1]['native'][0], base['g4']), 'G4 replay')
    bank = {m: forecasts(fit, meta, m, delta, support) for m in modes}
    predictions = {m+'__'+k: np.stack([r[k] for r in rows])
                   for m, rows in bank.items() for k in rows[0]}
    private = save(out, 'private.npz', **predictions, support=support, paid_delta=delta)

    check(digest(target) == e.TARGET and digest(owners/'owners.npz') == OWNERS, 'labels')
    with np.load(target) as t, np.load(owners/'owners.npz') as z:
        truth = score.labels(t)
        f, a = (states(z[key]) for key in ('fixed', 'active'))
    y, c = truth['y'], truth['contact']
    stable, focus, _ = e.cohorts(truth, base, hit)
    check(not ((f == 'REVIEW') | (a == 'REVIEW')).any() and np.array_equal(f == 'BLOCK', stable)
          and np.array_equal((f == 'BLOCK') | (a == 'BLOCK'), y), 'owner labels')
    groups = strata(f == 'BLOCK', a == 'BLOCK', c)
    pairs = changes(y, action)
    audit = json.loads((evaluation/'done.json').read_bytes())
    check(audit['fit'] == digest(fit/'done.json') and audit['private'] == digest(evaluation/'private.npz')
          and audit['mapped'] == digest(mapped/'done.json') and audit['h5'] == e.UPDATE, 'evaluation')
    results = {}
    with np.load(evaluation/'private.npz') as prior:
        for mode, rows in bank.items():
            results[mode] = {}
            for seed, x in zip(VARIANTS, rows, strict=True):
                check(np.array_equal(prior[mode+'__'+seed+'_native_risk'], x['risk'])
                      and np.array_equal(prior['g4__'+seed+'_paid_alarm'], g4[seed][1]['paid'][1]),
                      'matched J3 and G4')
                results[mode][seed] = summarize(x, g4[seed][1], groups, y, c, action, focus, pairs)
    controls = {}
    if 'source' in modes:
        source = bank['source'][-1]
        for mode in modes:
            if mode != 'source':
                control = bank[mode][-1]
                controls[mode] = {k: flips(source[k] >= .5, control[k] >= .5, groups)
                                  for k in ('risk', 'paid', 'guard')}
    seal(out, fit=audit['fit'], public=e.PUBLIC, h5=e.UPDATE, mapped=audit['mapped'],
         evaluation=digest(evaluation/'done.json'), owners=OWNERS, target=e.TARGET,
         source_vs=controls, private=private, variants=VARIANTS, modes=modes, results=results, threshold=.5,
         counts={k: int(m.sum()) for k, m in groups.items()}, extra_depth=66924,
         script=digest(Path(__file__)), scope='F3 train advisory only. Paid adds full-fit ticket contribution only to active, '
               'then per-seed max and probability mean. Guard retains supported native warnings '
               'without changing probabilities. Native compares with G4, paid and guard with I8. '
               'Flip arrays are [added alerts, removed alerts] by true stratum. '
               'Swapped effects use only the receiving side of each history pair.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
