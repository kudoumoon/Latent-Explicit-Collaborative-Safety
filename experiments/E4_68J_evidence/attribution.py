"""Evaluate sealed J2 feature substitutions. No prediction or threshold fitting."""
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
from experiments.E4_68F_relations import score
from experiments.E4_68G_relations.feedback import seal, digest
from experiments.E4_68I_convergence.review import PUBLIC, TARGET


def detail(a):
    x = np.asarray(a)
    if not x.size:
        return dict(n=0)
    return dict(n=len(x), positive=int((x > 0).sum()), negative=int((x < 0).sum()),
                mean=float(x.mean()), absolute=float(np.abs(x).mean()))


def changes(y, action):
    swaps, paired, safe = [], [], []
    for start in range(0, 39, 3):
        for h, j in permutations(range(start, start+3), 2):
            if h < j and not (y[h, 0] or y[j, 0]):
                safe.append((h, j))
            for a in np.where(y[h] & ~y[j])[0]:
                swaps.append((h, j, a))
                for left, right in score.equal_alt(action[start]):
                    if a in (left, right):
                        b = right if a == left else left
                        if y[h, b] == y[j, b]:
                            paired.append((h, j, a, b))
    score.check((len(swaps), len(paired), len(safe)) == (90, 62, 13), 'pair census')
    return tuple(np.array(v).T for v in (swaps, paired, safe))


def signs(donors, h, j):
    score.check(np.all((donors[:, h] == j).sum(0) == 1), 'donor')
    return (donors[:, h] == j).argmax(0)


def summarize(x, truth, action):
    y = truth['y']
    (h, j, a), (i, k, t, b), (u, w) = changes(y, action)
    ids, donor = x['ids'], x['donors']
    rank = score.rank(truth['proxy'].reshape(*score.SHAPE, -1), ids)
    hit = (rank[h, a] > 0) & (truth['kind'][h, a] == 1)
    orig = a == 0
    edits, full, logits = x['edits'], x['full'], x['logits']
    score.check(np.isfinite(edits).all() and edits.shape == (3, 2, 39, 34, 34, 2, 4), 'effects')

    def effect(z, s, d, test, anchor):
        fwd = z[:, signs(donor, s, d), s, test, anchor]
        rev = z[:, signs(donor, d, s), d, test, anchor]
        return (rev-fwd)*.5

    def report(z):
        delta = effect(z, h, j, a, a)
        change = effect(z, i, k, t, t)
        stable = effect(z, i, k, b, t)
        placebo = effect(z, u, w, 0, 0)
        contrast = change-stable
        ups = []
        for p in range(13):
            idx = i//3 == p
            if idx.any():
                ups.append(contrast[:, idx].mean())
        return dict(all=detail(delta.mean(0)), active_hit=detail(delta.mean(0)[hit]),
                    original=detail(delta.mean(0)[orig]), stable_original=detail(placebo.mean(0)),
                    changed=detail(change.mean(0)), stable=detail(stable.mean(0)),
                    did=detail(contrast.mean(0)), seed_did=[detail(row) for row in contrast],
                    parent_mean_did=detail(ups))

    rows = {}
    for arm, name in enumerate(('selected', 'matched')):
        z = edits[..., arm, :]
        mass = z[..., 0].diagonal(axis1=3, axis2=4).mean(0)
        row = dict(mass=detail(mass.ravel()), by_donor=[detail(q.ravel()) for q in mass])
        for c, key in enumerate(('vote', 'site', 'both'), 1):
            row[key] = report(z[..., c])
            shifted = logits[:, None] + z[..., c].diagonal(axis1=3, axis2=4)
            prob = lambda l: np.exp(-np.logaddexp(0., -l)).mean(0)
            toggled = (prob(shifted) >= .5) != (prob(logits)[None] >= .5)
            row[key]['warning_changes_2652'] = int(toggled.sum())
            new = prob(shifted) >= .5
            for owner, truth_at in [('receiver', np.broadcast_to(y, new.shape)), ('donor', y[donor])]:
                row[key][owner] = dict(
                    correct_warning_added=int((toggled & new & truth_at).sum()),
                    warning_lost=int((toggled & ~new & truth_at).sum()),
                    legal_warning_added=int((toggled & new & ~truth_at).sum()),
                    legal_warning_cleared=int((toggled & ~new & ~truth_at).sum()))
        rows[name] = row
    q = x['quality'].reshape(-1, 4)
    rows['balance'] = dict(zip(('selected_rms', 'control_rms', 'penalty_gap', 'validity_mismatch'),
                               q.mean(0).tolist()))
    rows['full'] = report(np.broadcast_to(full[..., None], (*full.shape, 34)))
    return rows


def main(out, prep, target, exchange):
    meta = json.loads((exchange/'done.json').read_bytes())
    score.check(meta['public'] == PUBLIC == digest(prep/'public.npz') and digest(target) == TARGET,
                'pinned editions')
    with np.load(target) as t, np.load(prep/'public.npz') as p:
        truth = score.labels(t)
        action = p['action']
    results = {}
    for mode in meta['modes']:
        path = exchange/(mode+'.npz')
        score.check(digest(path) == meta['files'][path.name], 'prediction hash')
        with np.load(path) as x:
            results[mode] = summarize(x, truth, action)
    seal(out, exchange=digest(exchange/'done.json'), results=results, target=TARGET,
         unit='logit difference, both directions averaged for each pair then averaged over seeds')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
