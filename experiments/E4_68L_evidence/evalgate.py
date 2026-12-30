"""L2. Evaluate sealed, advisory-only F3 gates. No fitting or execution.

Usage: python -B -m experiments.E4_68L_evidence.evalgate OUT PREP TARGET AUDIT DISPUTE GATE
The first three rows of a prediction array are seeds. Row 3 is the independently
routed ensemble. All decisions are sealed before joining any physical labels.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import SHAPE, check, digest, coverage

TAGS = ('6801', '6802', '6803', 'mean')
FLAGS = ('drop', 'isolated', 'unknown', 'hit')
MODES = ('signed', 'positive', 'isolated')
PARENT = np.broadcast_to((np.arange(39)//3)[:, None], SHAPE)
FULL = (len(TAGS), *SHAPE)


def checked_prob(x, shape):
    check(x.shape == shape and x.dtype.kind == 'f' and np.isfinite(x).all()
          and (x >= 0).all() and (x <= 1).all(), 'invalid probability bank')
    return x


def assemble(seed, ensemble):
    return np.concatenate((checked_prob(seed, (3, *SHAPE)), checked_prob(ensemble, SHAPE)[None]))


def decide(prior, floor, scope, proposal, isolated, rule):
    """A local contradiction only narrows the withdrawal cohort in the third arm."""
    check(rule in MODES and not (scope & floor).any(), 'scope or rule')
    original = floor | (prior >= .5)
    allowed = scope if rule == 'signed' else scope & (~original | (isolated & (rule == 'isolated')))
    score = np.where(allowed, proposal, prior)
    alarm = floor | (score >= .5)
    check(not ((alarm != original) & ~allowed).any(), 'unapproved change')
    return score, alarm


def policies(old, data, arms):
    prior, partner = (checked_prob(old[k], FULL) for k in ('I8_risk', 'partner'))
    floor, scope, ref = (old[k] for k in ('floor', 'scope', 'I8_alarm'))
    for bit in (floor, scope, ref):
        check(bit.dtype == bool and bit.shape == FULL, 'mask shape')
    check(np.array_equal(ref, floor | (prior >= .5)) and
          np.array_equal(scope, ~floor & (ref != (partner >= .5))), 'K5 disagreement replay')
    flags = {k: data[k] for k in FLAGS}
    check(all(x.shape == SHAPE and x.dtype == bool for x in flags.values()), 'receipt masks')
    check(not (flags['isolated'] & (~flags['drop'] | flags['hit'])).any(), 'isolated support')
    result = {'I8': (prior, ref)}
    comparisons = dict(either=np.maximum(prior, partner), both=np.minimum(prior, partner),
                       average=(prior+partner)/2)
    check(arms and len(set(arms)) == len(arms) and
          not set(arms).intersection([*comparisons, 'K5_scores', 'K5_source', 'I8']),
          'arm names')
    for name in ('scores', 'source'):
        comparisons['K5_'+name] = checked_prob(old[name+'_signed_risk'], FULL)
    for name in arms:
        comparisons[name] = assemble(data[name], data[name+'_mean'])
    for name, proposal in comparisons.items():
        for rule in MODES:
            key = name+'_'+rule
            point = decide(prior, floor, scope, proposal, flags['isolated'], rule)
            if name not in arms and rule != 'isolated':
                k = key.removeprefix('K5_')
                check(all(np.array_equal(x, old[k+'_'+s]) for x, s in zip(point, ('risk', 'alarm'))),
                      'K5 control mismatch '+key)
            result[key] = point
    return result, flags


def selection(mask, benefit, picked, score, group):
    """Compare changes only within direction and group.

    Expected beneficial edits = sum_g n_selected(g)*n_beneficial(g)/n(g).
    The pool includes every disagreement, including those blocked by the rule.
    Ranking is conditional on identical eligibility and is reported separately.
    """
    details = {}
    for g in np.unique(group[mask]):
        idx = mask & (group == g)
        chosen, good = picked[idx], benefit[idx]
        s = score[idx]
        n, edits, useful = len(s), int(chosen.sum()), int(good.sum())
        diff = s[good, None] - s[~good][None, :]
        details[int(g)] = dict(rows=n, useful=useful, edits=edits,
                               good_edits=int((chosen & good).sum()), expected=edits*useful/n,
                               choice=bool(diff.size and 0 < edits < n), pairs=diff.size,
                               wins=int((diff > 0).sum()), ties=int((diff == 0).sum()))

    totals = {k: sum(v[k] for v in details.values()) for k in
              ('rows', 'edits', 'useful', 'good_edits', 'expected', 'pairs', 'wins', 'ties')}
    auc = [(v['wins']+.5*v['ties'])/v['pairs'] for v in details.values() if v['pairs']]
    return dict(**totals, mixed=len(auc), selectable=sum(v['choice'] for v in details.values()),
                macro_auc=float(np.mean(auc)) if auc else None, groups=details)


def directions(scope, prior_alarm, alarm, risk, y, isolated, rule):
    result = {}
    for name, mask, benefit, confidence in (
            ('add', scope & ~prior_alarm, y, risk),
            ('remove', scope & prior_alarm, ~y, 1.-risk)):
        eligible = mask
        if name == 'remove' and rule != 'signed':
            eligible = mask & isolated & (rule == 'isolated')
        edits = alarm != prior_alarm
        check(not (edits & mask & ~eligible).any(), 'ineligible edit')
        common = (benefit, edits, confidence)
        result[name] = dict(parent=selection(eligible, *common, PARENT),
                            full_parent=selection(mask, *common, PARENT),
                            fold=selection(eligible, *common, PARENT % 4))
    return result


def feedback(scope, ref, flags, y, contact):
    def summarize(mask):
        parents = np.unique(PARENT[mask])
        return dict(n=int(mask.sum()), danger=int((mask & y).sum()),
                    free=int((mask & ~(y | contact)).sum()), contact=int((mask & contact).sum()),
                    parents=len(parents),
                    mixed_parents=sum(np.unique(y[mask & (PARENT == g)]).size == 2 for g in parents))

    bits = dict(all=np.ones_like(y), **flags, remaining=flags['drop'] & ~flags['isolated'])
    return {name: {k: summarize(m & flag) for k, flag in bits.items()} for name, m in
            [('panel', np.ones_like(y)), ('add', scope & ~ref), ('remove', scope & ref)]}


def sensitivity(alarm, ref, y, contact):
    """Rows include all three histories. Deleting a group never refits models."""
    inc, dec = alarm & ~ref, ref & ~alarm
    free = ~(y | contact)
    events = dict(recovered=inc & y, lost=dec & y, added_free=inc & free,
                  cleared_free=dec & free, added_contact=inc & contact, cleared_contact=dec & contact,
                  danger=y, free=free, contact=contact, missed=y & ~alarm,
                  false_free=free & alarm, false_contact=contact & alarm)
    grouped = {}
    for name, group, n in [('parent', PARENT, 13), ('fold', PARENT % 4, 4)]:
        counts = {k: np.bincount(group[m], minlength=n) for k, m in events.items()}
        grouped[name] = {k: v.tolist() for k, v in counts.items()}
        grouped['omit_'+name] = {k: (v.sum()-v).tolist() for k, v in counts.items()}
    return grouped


def compact(row):
    delta = row['vs_I8']
    brief = {k: row[k] for k in ('missed', 'false_free', 'false_contact', 'gap_alert', 'original')}
    brief.update({k: delta[k] for k in ('recovered', 'lost', 'added_free', 'cleared_free',
                                        'added_contact', 'cleared_contact')})
    brief.update(joint4=row['active']['joint4'], pair90=row['pair90']['correct'],
                 alt208=row['order']['alt']['win'], swap90=row['order']['swap']['win'])
    for direction, groups in row['selection'].items():
        brief[direction] = {k: groups['parent'][k] for k in
                            ('rows', 'mixed', 'selectable', 'macro_auc', 'good_edits', 'expected')}
    return brief


def main(out, prep, target, audit, dispute, gate):
    from experiments.E4_68K_relations.audit import e, measure
    from experiments.E4_68K_relations.final import AUDIT, loaded
    from experiments.E4_68K_relations.packet import DISPUTE

    check(digest(audit/'done.json') == AUDIT and digest(dispute/'done.json') == DISPUTE
          and digest(prep/'public.npz') == e.PUBLIC, 'upstream editions')
    a, d, g = [json.loads((folder/'done.json').read_bytes()) for folder in (audit, dispute, gate)]
    check(d['audit'] == AUDIT and d['extra_depth'] == 66924 and
          list(map(str, d['seeds'])) == list(TAGS[:-1]), 'K5 edition')
    old = loaded(dispute/'snapshot.npz', d, 'snapshot')
    bank, bits = policies(old, loaded(gate/'pred.npz', g, 'pred'), g['arms'])
    snapshot = {k+'_'+s: x for k, pair in bank.items() for s, x in zip(('risk', 'alarm'), pair)}
    snapshot.update({k: old[k] for k in ('scope', 'floor', 'partner')})
    files = {'snapshot.npz': e.save(out, 'snapshot.npz', **snapshot, **bits)}

    check(digest(target) == e.TARGET, 'F3 scoring edition')
    with np.load(target) as t:
        truth = e.score.labels(t)
    z = loaded(audit/'truth.npz', a, 'truth')
    action, support = e.geometry(prep/'public.npz')
    y, contact = truth['y'], truth['contact']
    check(np.array_equal(support, z['support']) and np.array_equal(contact, z['contact']) and
          np.array_equal(y, z['active'] | z['fixed']) and not (old['floor'] & ~support).any(),
          'truth or support mismatch')
    denominators = dict(danger=int(y.sum()), free=int((~(y | contact)).sum()),
                        contact=int(contact.sum()), original=len(y), original_danger=int(y[:, 0].sum()),
                        focus=int(z['focus'].sum()), active=int(z['avail'].sum()))
    check(list(denominators.values()) == [345, 977, 4, 39, 13, 143, 78], 'panel size')
    ref, scope = old['I8_alarm'], old['scope']
    receipts = {s: feedback(scope[i], ref[i], bits, y, contact) for i, s in enumerate(TAGS)}
    full, brief = {}, {}
    for name, (risk, alarm) in bank.items():
        full[name] = {}
        rule = 'signed' if name == 'I8' else name.rsplit('_', 1)[1]
        for i, s in enumerate(TAGS):
            row = measure(risk[i], alarm[i], truth, z['fixed'], z['active'], z['focus'], action, ref[i])
            check([row['order'][k]['n'] for k in ('swap', 'alt', 'did')] == [90, 208, 62],
                  'pair denominators')
            row['active'] = coverage(z['rank_g4'][z['avail']], alarm[i][z['avail']])
            row['selection'] = directions(scope[i], ref[i], alarm[i], risk[i], y, bits['isolated'], rule)
            row['grouped'] = sensitivity(alarm[i], ref[i], y, contact)
            if name == 'I8' or (name.removeprefix('K5_') in d['scores'] and name.startswith('K5_')):
                archived = d['scores'][name.removeprefix('K5_')][s]
                check(all(row[k] == archived[k] for k in ('missed', 'false_free', 'false_contact',
                          'original', 'pair90', 'active', 'vs_I8')), 'archived score drift')
            full[name][s] = row
        brief[name] = compact(full[name]['mean'])
    path = out/'stats.json'
    with open(path, 'x', opener=lambda p, f: os.open(p, f, 0o600)) as fp:
        json.dump(dict(scores=full, feedback=receipts), fp, allow_nan=False)
    files[path.name] = digest(path)
    e.seal(out, scores=brief, feedback=receipts['mean'], files=files, denominators=denominators,
           public=e.PUBLIC, target=e.TARGET, audit=AUDIT, dispute=DISPUTE, gate=digest(gate/'done.json'),
           pred=g['pred'], arms=g['arms'], seeds=d['seeds'], extra_depth=66924,
           scope='F3 train only. Advisory changes, no execution. Removal restricted to isolated in that arm.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
