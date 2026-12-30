"""Post-seal ledger replay. Anonymous aggregates, private per-action support traces."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.E4_68G_relations.surface_risk import (score, labels, take, sensitivity,
                                                       digest, seal, outcomes)
from experiments.E4_68G_relations.surface_reply import TICKETS, addresses
from experiments.E4_68G_relations.tickets import read
from experiments.E4_68G_relations.posterior import private_csv
from experiments.E4_68G_relations.surface_cases import change
from experiments.E4_68G_relations.surface_fit import PUBLIC
from .ledger import (ARMS, CODES, FIELDS, purchases, support, targets, coverage, f, r)
from .choice import order
from . import budgets


def alert(p, before, y, contact):
    b = p >= .5
    return dict(missed=int((y & ~b).sum()), false_free=int((~y & ~contact & b).sum()),
                false_contact=int((contact & b).sum()), change=change(before, p, y, contact))


def split(x, y, contact):
    return dict(total=int(x.sum()), groups=int(x.reshape(13, -1).any(1).sum()),
                danger=int((x & y).sum()), free=int((x & ~y & ~contact).sum()),
                contact=int((x & contact).sum()))


def physical(book, free, prior, held):
    y, contact = held['y'], held['contact']
    old, now = book['old'], book['now']
    r.check(not (book['drop'] & ~old).any() and not (now & ~free[:, :, None]).any(),
            'bad scope')
    all_slots = (-2, -1)
    prior_old, post_old = old.any(-1), (old & ~book['drop']).any(-1)
    dropped = book['drop'].any(-1)
    more = book['hit']
    r.check(np.array_equal(more.any(all_slots), held['hit'])
            and np.array_equal(book['refute'].any(all_slots), held['refute'])
            and np.array_equal(free.any(-1), held['center']), 'prior protocol')
    any_drop = dropped.any(all_slots)
    frozen = prior >= .5
    seen = free.any(-1)
    new = more.any(all_slots)
    signals = dict(g4=frozen, free_center=seen, combined=frozen | seen,
                   paid_only=frozen | (new & ~seen), current=frozen | seen | new,
                   velocity=frozen | seen | book['center_flow'].any(all_slots),
                   paid_velocity=frozen | seen | book['center_flow'].any(all_slots)
                   | book['moving'].any(all_slots),
                   stale=frozen | seen | prior_old.any(all_slots),
                   updated=frozen | seen | new | post_old.any(all_slots),
                   all_paid=frozen | seen | new | book['surviving'].any(all_slots))
    flags = dict(refute=held['refute'], gap=held['gap'], missing=held['missing'],
                 border=held['border'], withdraw=any_drop, new_without_center=new & ~seen,
                 no_old_center_withdraw=held['refute'] & ~any_drop,
                 other_old_held=any_drop & post_old.any(all_slots),
                 last_old=any_drop & ~post_old.any(all_slots),
                 same_slot_held=(dropped & post_old).any(all_slots),
                 same_slot_new=(dropped & more).any(all_slots),
                 other_site_old=(dropped.any(-1) & (post_old.any(-1).sum(-1, keepdims=True)
                                                    > post_old.any(-1).astype(int))).any(-1),
                 still_at_risk=any_drop & (new | seen | post_old.any(all_slots)),
                 cleared_in_combination=signals['stale'] & ~signals['updated'])
    stats = {k: split(v, y, contact) for k, v in flags.items()}
    crit = {k: alert(p, frozen, y, contact) for k, p in signals.items()}
    return dict(events=stats, alerts=crit, after_update=change(signals['stale'],
                signals['updated'], y, contact), paid_after_free=change(signals['combined'],
                signals['current'], y, contact))


def response_quality(p, t, annotated):
    def binary(x, y):
        r.check(x.shape == y.shape and np.isfinite(x).all(), 'reply compatibility')
        x, y = x.astype(float), y.astype(bool)
        return dict(n=x.size, n_pos=int(y.sum()), brier=float(np.square(x-y).mean()) if x.size else None,
                    brier_zero=float(y.mean()) if x.size else None,
                    mean_pos=float(x[y].mean()) if y.any() else None,
                    mean_neg=float(x[~y].mean()) if (~y).any() else None)
    reply = {k: binary(p[..., i], t[..., i]) for i, k in enumerate(CODES[:3])}
    for i in (3, 4):
        x, y = p[..., i].mean(-1), t[..., 0, i]
        r.check(np.array_equal(y, t[..., 1, i]), 'one-second label')
        reply[CODES[i]] = binary(x, y)
        if i == 4:
            reply['sync_observed'] = binary(x[annotated], y[annotated])
    return reply


def apply(logits, mask):
    # Seed logits are reduced independently over their active hypotheses.
    r.check(logits.shape[1:] == mask.shape and mask[..., 0].all(), 'source layout')
    return np.exp(-np.logaddexp(0., -np.where(mask[None], logits, -np.inf)
                                .max((-1, -2, -3)).astype(float)))


def masks(book):
    center = torch.from_numpy(np.concatenate([book['old'], book['now'][..., None]], -1))
    replies = {k: torch.from_numpy(book[k]) for k in FIELDS}
    paid = torch.ones(39, 1, 4, 1, dtype=torch.bool)
    before = support(center, replies, ~paid).numpy()
    result = {k: support(center, replies, paid, k).numpy()
              for k in ('local', 'withdraw', 'add', 'blanket')}
    result['before'] = before
    # Noninterference includes the other time in the same address.
    changed = before ^ result['local']
    r.check(not changed[..., [0, 3]].any()
            and np.array_equal(changed[..., 1:3], book['drop'])
            and np.array_equal(changed[..., 4], book['hit'])
            and np.array_equal(changed[..., 5], book['fresh_old']), 'unrelated source changed')
    # Test every prefix. Future replies must have no effect.
    for idx in range(5):
        buy = (torch.arange(4) < idx)[None, None, :, None]
        observed = support(center, replies, buy).numpy()
        r.check(np.array_equal(observed[:, :, :idx], result['local'][:, :, :idx])
                and np.array_equal(observed[:, :, idx:], before[:, :, idx:]), 'noncausal prefix')
    result['first'] = np.concatenate([result['local'][:, :, :1], before[:, :, 1:]], 2)
    result['second'] = np.concatenate([result['local'][:, :, :2], before[:, :, 2:]], 2)
    return result


def read_out(folder, arm):
    fresh = arm == 'swap'
    scores, answers = [], []
    for seed in f.SEEDS:
        path = folder/f'{"relation" if fresh else arm}_{seed}.npz'
        with np.load(path) as data:
            scores.append(data['swapped' if fresh else 'scores'])
            answers.append(data['wrong_reply' if fresh else 'forecast'])
    scores, answers = np.stack(scores), np.mean(answers, 0, dtype=float)
    r.check(scores.shape == (3, 39, 34, 4, 2, 6) and answers.shape == (39, 34, 4, 2, 5)
            and np.isfinite(scores).all() and ((answers >= 0) & (answers <= 1)).all(), 'readout')
    return scores, answers


def scheduling(folder, free):
    plans = {}
    for arm in ARMS:
        if arm == 'no_aux':
            continue
        with np.load(folder/(arm+'_orders.npz')) as seq:
            plans[arm] = {k: seq[k] for k in seq.files}
        p = read_out(folder, arm)[1][..., 0]
        for key, indices in plans[arm].items():
            gap = key.startswith('gap_')
            desired = order(p*(~free[:, :, None]) if gap else p, key.split('_')[-1])
            r.check(np.array_equal(desired, indices), 'precommitted orders')
    return plans

def learned(out, trained, book, proxy, annotated, held, actions, prior):
    y, contact = held['y'], held['contact']
    replies = {k: torch.from_numpy(book[k]) for k in FIELDS}
    truth = targets(replies, torch.from_numpy(y), torch.from_numpy(proxy),
                    torch.from_numpy(held['center'])).numpy()
    checks = masks(book)
    results, cases = {}, {}
    for arm in (*ARMS, 'swap'):
        logits, expectation = read_out(trained, arm)
        effect = {k: apply(logits, v) for k, v in checks.items()}
        mean = {k: v.mean(0) for k, v in effect.items()}
        r.check((mean['add'] >= mean['local']).all() and
                (mean['withdraw'] <= mean['before']).all()
                and (mean['withdraw'] <= mean['local']).all()
                and (mean['local'] >= mean['blanket']).all(), 'scope order')
        keys = list(mean)
        mean.update({k+'_G4': np.maximum(mean[k], prior) for k in ('before', 'local')})
        scored = {}
        for k, p in mean.items():
            baseline = mean['before_G4' if k.endswith('_G4') else 'before']
            scored[k] = score(p, baseline, actions, held)
        paired = {str(seed): {k: outcomes(effect[k][j], effect['before'][j], y, contact)
                  for k in ('before', 'local')} for j, seed in enumerate(f.SEEDS)}
        changed = mean['local'] != mean['before']
        down = mean['local'] < mean['before']
        r.check(not (down & ~book['drop'].any((2, 3, 4))).any()
                and not ((mean['local'] > mean['before'])
                         & ~(book['hit'] | book['fresh_old']).any((2, 3))).any(), 'support drift')
        results[arm] = dict(stages=scored, seeds=paired, changed=split(changed, y, contact),
                            reduced=split(down, y, contact),
                            after_g4=change(prior, mean['local_G4'], y, contact),
                            forecast=None if arm == 'no_aux' else
                            response_quality(expectation, truth, annotated))
        for k in ('before', 'local', 'add', 'withdraw', 'blanket', 'first', 'second'):
            cases[arm+'_'+k] = mean[k]
        if arm == 'relation':
            np.savez(out/'lineage.npz', logits=logits, prior=prior, expectation=expectation,
                     **{'active_'+k: checks[k] for k in keys})
    contrast = {}
    base = results['relation']['stages']
    for arm in results:
        comp = results[arm]['stages']
        contrast[arm] = {k: sensitivity(base[k]['parents'], comp[k]['parents'])
                         for k in ('before', 'local')}
    contrast['pre_post'] = sensitivity(base['local']['parents'], base['before']['parents'])
    return results, cases, contrast


def main(out, public, target, tiles, trained, replies, mapped, tickets):
    torch.set_num_threads(1)
    meta = json.loads((trained/'done.json').read_bytes())
    r.check(meta['public'] == digest(public) == PUBLIC and meta['tiles'] == digest(tiles/'done.json')
            and meta['target'] == digest(target) and digest(tickets) == TICKETS
            and tuple(meta['arms']) == ARMS and tuple(meta['labels']) == CODES, 'predictions')
    for name, sha in meta['files'].items():
        r.check(Path(name).name == name and digest(trained/name) == sha, 'sealed predictions')
    with np.load(public) as data:
        free, actions = coverage(data), data['action']
    plans = scheduling(trained, free)
    fixed = addresses(tickets)
    records = read(tickets)
    with np.load(mapped/'learned.npz') as g4:
        prior = g4['risk'].astype(float)
    with np.load(target) as truth:
        tables = r.annotations(truth)
    pools, cases = {}, {}
    for policy in ('geometry', 'point'):
        q = purchases(tiles, policy)
        ids = q['ids']
        r.check(np.array_equal(fixed[policy], ids), 'ticket identity')
        triggers = np.array([int(row['trigger']) for row in records if row['method'] == policy])
        triggers = triggers.reshape(39, 4, 34)
        r.check((triggers == triggers[..., :1]).all(), 'trigger conservation')
        source = take(tables['source']['noncenter'], ids)
        sync = take(tables['sync']['noncenter'], ids)
        known = sync | take(tables['local_clear']['noncenter'], ids)
        held = labels(target, replies, ids, mapped)
        y, contact = held['y'], held['contact']
        pools[policy] = dict(physical=physical(q, free, prior, held),
                             budget=budgets.audit(q, free, triggers[..., 0], sync, source, y, contact,
                                                  prior, plans if policy == 'geometry' else {}))
        for k in ('hit', 'refute', 'missing', 'border', 'sync', 'source'):
            cases[policy+'_'+k] = held[k]
        cases[policy+'_drop'] = q['drop'].any((2, 3, 4))
        if policy == 'geometry':
            reference = score(prior, prior, actions, held)
            metrics, updates, contrast = learned(out, trained, q, sync, known, held, actions, prior)
            cases.update(dict(y=y, contact=contact, center=held['center'], prior=prior, **updates))
            r.check([reference[k] for k in ('missed', 'false_free', 'false_contact')] == [175, 80, 4],
                    'G4 reference changed')
    rows = [dict(h=h, d=d, **{k: float(v[h, d]) for k, v in cases.items()})
            for h, d in np.ndindex(y.shape)]
    private_csv(out/'actions.csv', rows)
    eligible = {k: split(v['noncenter'].any(2), y, contact) for k, v in tables.items()}
    seal(out, trained=digest(trained/'done.json'), tiles=meta['tiles'], public=PUBLIC,
         target=meta['target'], pools=pools, eligible=eligible, g4=reference, models=metrics,
         paired=contrast, files={k: digest(out/k) for k in ('lineage.npz', 'actions.csv')})


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
