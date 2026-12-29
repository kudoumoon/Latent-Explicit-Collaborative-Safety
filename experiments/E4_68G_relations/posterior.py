"""One-reply Bayesian risk update on paid F3 training observations. No permissions.

python -B -m experiments.E4_68G_relations.posterior ROOT PRED TARGETS REPLIES OUT
"""
import csv
import os
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as f
from .feedback import SHAPE, digest, flags, seal

METHODS = ('geometry', 'value')
UPDATES = ('prior', 'posterior', 'reversed', 'pooled')


def private_csv(path, rows):
    with open(path, 'x', newline='', opener=lambda name, mode: os.open(name, mode, 0o600)) as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate(p, likelihood):
    f.check(p.shape == SHAPE[:2] and likelihood.shape == (*SHAPE, 2, 4), 'prediction shape')
    f.check(((p >= 0) & (p <= 1)).all() and ((likelihood >= 0) & (likelihood <= 1)).all()
            and np.allclose(likelihood.sum(-1), 1., rtol=0., atol=1.e-6),
            'invalid prior or conditional distribution')


def expected(p, likelihood):
    """Model-implied Brier reduction per candidate and address, before seeing any reply."""
    a, b = likelihood[..., 0, :], likelihood[..., 1, :]
    prior = p[:, None, None]
    q = (1.-prior)*a + prior*b
    shift = prior*(1.-prior)*(b-a)
    # A zero-mass event contributes nothing to an expectation. It cannot be observed.
    return np.divide(shift**2, q, out=np.zeros_like(q), where=q > 0).sum(-1)


def update(p, likelihood, reply):
    """Each candidate has one reply, likelihood conditioned on legal or BLOCK."""
    a, b = likelihood[np.arange(len(p)), :, reply].T
    q = (1.-p)*a + p*b
    f.check((q > 0).all(), 'zero predicted mass for a purchased reply')
    return p*b/q


def plan(score, delta):
    """Four different shared addresses. Fix the optional single-ticket choices in advance."""
    chosen, triggers = [], []
    for _ in range(f.FEE):
        patch, trigger = f.choose('score', {'score': score}, chosen, None, None)
        chosen.append(patch)
        triggers.append(trigger)
    return chosen, triggers, delta[:, chosen].argmax(1)


def purchase(h, center, k, end, buy, p, likelihood):
    basis = f.motion_basis(end)
    act = end @ basis
    y, x = np.divmod(np.arange(f.PATCHES), 52)
    ray = f.rays(12*x+6, 12*y+6, k, basis)
    yy, xx = np.indices((12, 12))
    initial = {f'center{t}': f.projected(z, ray, act).sum(1)
               for t, z in zip(f.FRAMES, center)}
    geometry = f.priorities(center, ray, act, p, np.zeros((len(p), f.PATCHES)))['geometry']
    delta = expected(p, likelihood)
    rows = []
    for name, score in zip(METHODS, (geometry, delta)):
        chosen, triggers, use = plan(score, delta)
        for j, (patch, trigger) in enumerate(zip(chosen, triggers)):
            tile = buy(patch)
            f.check(np.array_equal(tile[:, 6, 6], center[:, patch]), 'center consistency')
            local = f.rays(12*x[patch]+xx, 12*y[patch]+yy, k, basis)
            counts = f.review(tile, local, act)
            values = flags(tile, counts)
            for d in range(len(p)):
                receipt = {key: int(v[d]) for key, v in {**initial, **counts, **values}.items()}
                rows.append(dict(method=name, h=h, d=d, rank=j+1, patch=patch, trigger=trigger,
                                 use=int(j == use[d]), expected=float(delta[d, patch]),
                                 response=receipt['hit'] + 2*receipt['refute'], **receipt))
    return rows


def readings(rows, risk, like):
    """All selections and posterior calculations precede access to the scoring bank."""
    result = []
    for name in METHODS:
        seq = [r for r in rows if r['method'] == name]
        f.check([(r['h'], r['rank'], r['d']) for r in seq] ==
                [(h, j+1, d) for h, j, d in np.ndindex(39, 4, 34)], 'incomplete tickets')
        for h in range(39):
            block = seq[h*136:(h+1)*136]
            for stage in ('first', 'one_of_four'):
                selected = [r for r in block if (r['rank'] == 1 if stage == 'first' else r['use'])]
                selected.sort(key=lambda r: r['d'])
                f.check([r['d'] for r in selected] == list(range(34)), 'one ticket per action')
                patch = [r['patch'] for r in selected]
                response = np.array([r['response'] for r in selected])
                p = risk[h]
                local = like[h, np.arange(34), patch]
                # For each chosen address, average the two conditional tables over this
                # history's public action bank. Do not mix different addresses or histories.
                pooled = like[h].mean(0)[patch]
                estimates = dict(prior=p, posterior=update(p, local, response),
                                 reversed=update(p, local[:, ::-1], response),
                                 pooled=update(p, pooled, response))
                for d, r in enumerate(selected):
                    result.append(dict(stage=stage, **r, **{k: float(v[d]) for k, v in estimates.items()}))
    return result


def outcomes(p, prior, y, contact):
    alert, before = p >= .5, prior >= .5
    free = ~y & ~contact
    delta = (p-y)**2 - (prior-y)**2
    return dict(n=y.size, block=int(y.sum()), free=int(free.sum()), contact=int(contact.sum()),
                brier=float(((p-y)**2).mean()), brier_change=float(delta.mean()),
                improved=int((delta < 0).sum()), worsened=int((delta > 0).sum()),
                missed=int((y & ~alert).sum()), false_free=int((free & alert).sum()),
                false_contact=int((contact & alert).sum()), new_miss=int((y & before & ~alert).sum()),
                recovered=int((y & ~before & alert).sum()), new_false=int((~y & ~before & alert).sum()),
                cleared_false=int((~y & before & ~alert).sum()))


def summarize(seq, y, contact):
    f.check([(r['h'], r['d']) for r in seq] == list(np.ndindex(39, 34)), 'action order')
    trigger = np.array([r['trigger'] == r['d'] for r in seq])
    delta = np.array([r['expected'] for r in seq])
    p = {key: np.array([r[key] for r in seq]) for key in UPDATES}
    base = p['prior']
    by_arm = {}
    for name, pred in p.items():
        total = outcomes(pred, base, y.ravel(), contact.ravel())
        by_arm[name] = dict(**total, parents=[outcomes(*(v.ravel()[j:j+102] for v in
                            (pred, base, y, contact))) for j in range(0, y.size, 102)])
    gain = (base-y.ravel())**2 - (p['posterior']-y.ravel())**2
    # An action only contributes once. Trigger is a subset of those same paid reads.
    result = dict(updates=by_arm, expected_mean=float(delta.mean()), realized_mean=float(gain.mean()),
                  codes=np.bincount([r['response'] for r in seq], minlength=4).tolist())
    if seq[0]['stage'] == 'first':
        f.check(trigger.sum() == 39, 'first-ticket triggers')
        result['trigger'] = dict(actions=39, expected_mean=float(delta[trigger].mean()),
                                 realized_mean=float(gain[trigger].mean()),
                                 **outcomes(p['posterior'][trigger], base[trigger], y.ravel()[trigger],
                                            contact.ravel()[trigger]))
    return result


def score(rows, estimates, labels, replies, out):
    with np.load(labels, allow_pickle=False) as t:
        y, contact = t['y'], t['contact']
        f.check(y.shape == contact.shape == SHAPE[:2] and y.sum() == 345 and
                contact.sum() == 4 and not (y & contact).any(), 'training roster')
        tables = f.annotations(t)
    with np.load(replies, allow_pickle=False) as bank:
        hit, refute, center = bank['hit'], bank['refute'], bank['center']
    for r in rows:
        h, d, patch = r['h'], r['d'], r['patch']
        f.check(r['hit'] == hit[h, d, patch] and r['refute'] == refute[h, d, patch] and
                (r['center48'] > 0) == center[h, d], 'purchased response mismatch')
    methods, scored = {}, []
    for name in METHODS:
        seq = [r for r in rows if r['method'] == name]
        coverage = [f.score_action(seq[h*136+d:(h+1)*136:34], tables)
                    for h, d in np.ndindex(39, 34)]
        groups = {}
        for key, mask in [('all', np.ones_like(y)), ('BLOCK', y), ('FREE', ~y & ~contact),
                          ('CONTACT', contact)]:
            groups[key] = dict(n=int(mask.sum()), **{
                k: int(sum(row[k] for row, selected in zip(coverage, mask.ravel()) if selected))
                for k in coverage[0]})
        methods[name] = dict(coverage=groups)
        for stage in ('first', 'one_of_four'):
            selected = [r for r in estimates if r['method'] == name and r['stage'] == stage]
            methods[name][stage] = summarize(selected, y, contact)
            for r in selected:
                i = r['h'], r['d']
                label = int(y[i])
                scored.append(dict(**r, block=label, contact=int(contact[i]),
                                   realized=(r['prior']-label)**2 - (r['posterior']-label)**2,
                                   **{'four_'+k: v for k, v in coverage[34*i[0]+i[1]].items()}))
    private_csv(out/'scored.csv', scored)
    return methods


def main(root, predictions, labels, replies, out):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(predictions, allow_pickle=False) as pred:
        p, likelihood = pred['risk'].astype(float), pred['like'].astype(float)
    validate(p, likelihood)
    rows = []
    for h, (folder, k, end) in enumerate(f.requests(root)):
        center, buy = f.reader(folder)
        rows.extend(purchase(h, center, k, end, buy, p[h], likelihood[h]))
    private_csv(out/'tickets.csv', rows)
    estimates = readings(rows, p, likelihood)
    private_csv(out/'updates.csv', estimates)
    files = {name: digest(out/name) for name in ('tickets.csv', 'updates.csv')}
    results = score(rows, estimates, labels, replies, out)
    files['scored.csv'] = digest(out/'scored.csv')
    seal(out, methods=results, predictions=digest(predictions), targets=digest(labels),
         replies=digest(replies), files=files, per_method=dict(
             histories=39, tickets=156, extra_depth=66924, action_matches=5304,
             first_tickets=39, first_extra_depth=16731, first_action_matches=1326),
         scope='F3 train single-reply risk, no permissions or executed actions')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
