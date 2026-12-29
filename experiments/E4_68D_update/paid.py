"""D2. Nine separate C5 first reads. Family-local queues after a paid miss.

Each score and address is fixed before consulting the second measurement. Ranks
describe exhaustive offline queues. A capped arm consumes only its own prefix.
"""
import csv
import json

import numpy as np

from experiments.E4_68C_future import dispatch as d, policy
from wms.safemove import require


CAPS = (1, 2, 4, 8, 12)
FAMILY = d.r.c.old.FOLD
CENTER = d.r.CENTER
PICK = d.r.serve.pick


def bayes_logit(pred, branch):
    """Posterior odds after a miss are prior odds times (1 - q_first).

    Rank p*(1-q_first)/(1-p*q_first) without dividing two rounded zeros.
    As for C, q is conditional on danger, not a marginal hit probability.
    """
    event = np.logaddexp.accumulate(pred['neutral_event'][:, :, 0], axis=1)
    q1 = pred['neutral_q'][:, :, 0, branch]
    return (event - np.logaddexp(0., q1)).reshape(d.SHAPE)


def source_peak(pred, first, flags):
    """C's maximum interval-first-support logit, using the purchased prefix only."""
    peak = np.full((*d.SHAPE, 9), -1.)
    for j in range(3):
        i, s = np.where(first[1, ..., j] == 0)
        t = np.arange(j+1)
        ix = i, s, j
        key = (2*i+s)[:, None], t, 1+first[0][ix][:, None]
        bit = (flags[ix][:, None] >> t) & 1
        logits = np.where(bit[..., None], pred['refute_source'][key],
                          pred['neutral_source'][key])
        peak[ix] = logits.max(axis=1)
    return peak


def updates(row, first, bank):
    """No observation, miss only, local flags, then actual measured feedback."""
    pred = row['pred']
    hidden, empty = {}, {}
    for name in ('event', 'source', 'q'):
        x = pred['neutral_'+name]
        for state in ('neutral_', 'refute_'):
            hidden[state+name] = np.broadcast_to(x[:, :, :1], x.shape)
            empty[state+name] = x
    # Eliminate the reply before aggregation. No feedback must recover the
    # original values exactly, even for a model with measured-clearance inputs.
    masked = d.posterior(hidden, first, bank)
    active = first[1] == 0
    for key in ('risk', 'site', 'q'):
        require(np.array_equal(masked[key][active], row[key][active]), 'masked reply changed prior')
    miss = d.posterior(empty, first, bank)
    binary = d.posterior(pred, first, bank)
    actual = d.posterior(row['paid'], first, bank) if 'paid' in row else binary
    actual = dict(actual, peak=source_peak(row.get('paid', pred), first, actual['flags']))
    return miss, binary, actual


def queues(first, branch, row, bank, low):
    """Unmixed family priorities. No second read, label or future prefix is an input."""
    active = first[1] == 0
    miss, binary, actual = updates(row, first, bank)
    peak = np.maximum.accumulate(row['pred']['neutral_source'][:, :, 0], axis=1)
    peak = peak.reshape(*d.SHAPE, 9)
    base = dict(p=row['risk'], post_p=actual['risk'], empty_p=miss['risk'],
                flags_p=binary['risk'], bayes=bayes_logit(row['pred'], branch),
                length=np.broadcast_to(np.arange(3), d.SHAPE))
    ranks = {k: policy.ranks(v, active, FAMILY) for k, v in base.items()}
    locations = dict(prior=row, post=actual, empty=miss)
    if 'paid' in row:
        locations['flags'] = binary
    plans = {}
    for label, reading in locations.items():
        site = d.choose(reading['site'], first)
        q, post_q = PICK(row['q'], site), PICK(actual['q'], site)
        signals = dict(q=q, pq=q*row['risk'], source=PICK(peak, site),
                       post_q=post_q, post_pq=post_q*actual['risk'],
                       post_source=PICK(actual['peak'], site), geometry=PICK(low, site))
        order = dict(ranks, **{k: policy.ranks(v, active, FAMILY) for k, v in signals.items()})
        plans[label] = site, order
    return plans, actual['flags']


def fixed(first, static):
    plans = {}
    active = first[1] == 0
    for name, (score, signal) in static.items():
        site = d.choose(score, first)
        plans[name] = site, dict(own=policy.ranks(PICK(signal, site), active, FAMILY))
    return plans


def counts(mask):
    return np.bincount(FAMILY[np.where(mask)[0]], minlength=6)


def profile(first, truth):
    """Charges and denominators shared by every policy, indexed by first tile and family."""
    danger = truth == 'PENETRATION'
    calls = np.stack([counts(a[0] >= 0) for a in first])
    misses = np.stack([counts(a[1] == 0) for a in first])
    remaining = np.stack([counts((a[1] == 0) & danger) for a in first])
    refuted = np.stack([counts((a[2] == 1) & danger) for a in first])
    hits = np.stack([counts((a[1] > 0) & danger) for a in first])
    legal = np.stack([counts((a[1] > 0) & ~danger) for a in first])
    second = np.minimum(misses, np.asarray(CAPS)[:, None, None])
    total = (calls+second).sum((1, 2))
    center = (calls[CENTER]+second[:, CENTER]).sum(1)
    return dict(first=calls.tolist(), first_fixed=hits.tolist(), first_legal_rejected=legal.tolist(),
                misses=misses.tolist(), unsafe_misses=remaining.tolist(),
                unsafe_refuted=refuted.tolist(), second=second.tolist(),
                first_total=int(calls.sum()), first_fixed_total=int(hits.sum()),
                unsafe_misses_total=int(remaining.sum()), center_misses=int(remaining[CENTER].sum()),
                second_total=second.sum((1, 2)).tolist(), total=total.tolist(),
                full_total=int((calls+misses).sum()), full_pixels=int((calls+misses).sum())*1024,
                pixels=(1024*total).tolist(), center_total=center.tolist(),
                center_pixels=(1024*center).tolist())


def add_hits(summary, orders, hit, branch):
    family = FAMILY[np.where(hit)[0]]
    for key, order in orders.items():
        selected = order[hit]
        require((selected >= 1).all(), 'unranked purchase')
        by_family = np.array([np.bincount(family[selected <= n], minlength=6) for n in CAPS])
        row = summary.setdefault(key, dict(family=np.zeros_like(by_family), full=0))
        row['full'] += len(selected)
        row['family'] += by_family
        if branch == CENTER:
            row['center'] = by_family.sum(1).tolist()


def finish(tables):
    for arms in tables.values():
        for group in arms.values():
            for row in group.values():
                row['all'] = row['family'].sum(1).tolist()
                row['family'] = row['family'].tolist()


def study(out, models, panel, bank, truth):
    ids, base = panel['ids'], panel['base']
    require(base.shape == truth.shape == d.SHAPE and ids.shape == (168, 2, 9)
            and all(np.unique(x).size == 18 for x in ids) and np.array_equal(ids, bank['ids'])
            and bank['counts'].shape == bank['refuted'].shape == (*d.SHAPE, 9)
            and np.isin(truth, ('PENETRATION', 'FREE', 'CONTACT')).all()
            and np.isin(base, d.r.d.OUTCOMES).all() and models and 'fixed' not in models, 'C5 panel')
    _, static = d.initial(panel, models)
    allow = base == 'PASS'
    low = static['geometry'][1]
    first = [d.r.pay(allow, np.full(d.SHAPE, b), bank) for b in range(9)]
    danger = truth == 'PENETRATION'
    # All unsafe permits and any normal permit with an unexpected witness.
    # This selection is for publication only. Every miss enters each queue.
    audit = allow & (danger | np.any([a[1] > 0 for a in first], axis=0))
    scores, legal, archive, changes = {}, {}, {}, {}
    def reassignment(i, s, j, ix, plans, value):
        if 'flags' not in plans:
            return
        motion = plans['post'][0][ix]
        frozen = plans['flags'][0][ix]
        if motion != frozen:
            value['all'] += 1
            value['unsafe'] += int(danger[ix])
            value['gain'] += int(bank['counts'][i,s,j,motion]>0 and bank['counts'][i,s,j,frozen]==0)
            value['loss'] += int(bank['counts'][i,s,j,motion]==0 and bank['counts'][i,s,j,frozen]>0)
    names = 'p post_p empty_p flags_p bayes length q pq source post_q post_pq post_source geometry own'.split()
    with (out/'paid_first.csv').open('x', newline='') as f, (out/'paid_misses.csv').open('x', newline='') as g:
        w, v = (csv.writer(x, lineterminator='\n') for x in (f, g))
        key = 'branch family history side prefix'.split()
        w.writerow([*key, 'truth', 'tile1', 'count1', 'refuted1'])
        v.writerow(['model', 'address', *key, 'bits', 'tile2', 'count2', 'refuted2',
                    *['rank_'+n for n in names]])
        for b, a in enumerate(first):
            for i, s, j in zip(*np.where(allow)):
                w.writerow([b, FAMILY[i], i, s, j, truth[i,s,j], ids[i,s,b], *a[1:,i,s,j]])
            active = a[1] == 0
            for model, row in [('fixed', None), *models.items()]:
                if model == 'fixed':
                    plans, bits = fixed(a, static), None
                else:
                    plans, bits = queues(a, b, row, bank, low)
                if 'flags' in plans:
                    change = changes.setdefault(model,dict(all=0,unsafe=0,gain=0,loss=0))
                    for i,s,j in zip(*np.where(active)):
                        reassignment(i,s,j,(i,s,j),plans,change)
                for loc, (site, order) in plans.items():
                    require((site[active] != b).all(), 'repurchase')
                    paid = d.r.pay(active, site, bank)
                    archive[f'{model}__{loc}__{b}'] = np.stack(
                        [paid[0],paid[1],paid[2]]+[order[k] for k in names if k in order]).astype(np.int16)
                    hit = paid[1] > 0
                    add_hits(scores.setdefault(model, {}).setdefault(loc, {}), order, hit & danger, b)
                    if np.any(audit & ~danger):
                        add_hits(legal.setdefault(model, {}).setdefault(loc, {}), order, hit & ~danger, b)
                    for i, s, j in zip(*np.where(audit & active)):
                        ix = i, s, j
                        v.writerow([model, loc, b, FAMILY[i], *ix, '' if bits is None else bits[ix],
                                    ids[i,s,site[ix]], *paid[1:,i,s,j],
                                    *(order[k][ix] if k in order else '' for k in names)])
    finish(scores)
    finish(legal)
    compressed = d.r.d.seal(out/'rank_receipts.npz', archive)
    report = dict(reassigned_by_gap=changes,rank_receipt_columns=names,
                  caps=list(CAPS), center=CENTER, costs=profile(first, truth),
                  fixed_second=scores, legal_rejected_second=legal,
                  measured=[m for m, r in models.items() if 'paid' in r],
                  scope='C5 offline. Nine counterfactual branches reuse the same permits. '
                        'No execution. Strict counts alone add rejection. Each call costs 1024 '
                        'depth pixels. No inference, storage or latency charge.',
                  axes='First and miss matrices are branch x family. Second is cap x branch x family. '
                       'fixed_second[model][address][priority] has all and center by cap, family '
                       'by cap x family summed across branches. full is the separately charged '
                       'exhaustive counterfactual without a cap. Empty legal table means zero. '
                       'Add first corrections separately. Ledger ranks are 1-based per branch and '
                       'family, ties by history, side, prefix. Buy iff rank <= cap. Ledger includes '
                       'unsafe permits and any legal permit with a strict hit at any site.',
                  rules='prior drops the paid address only. empty uses a neutral miss without flags '
                        'or clearance. flags uses local bits without clearance. post uses bits and '
                        'measured clearance where available, else flags alone. All no-observation '
                        'replays equal prior. q and source use the specified second address. '
                        'source ranks maximum first-support logit through the requested prefix. '
                        'length favors longer. geometry ranks coarse support. fixed uses C geometry, '
                        'registered RGB tie-break or old gap under their original priority. '
                        'bayes ranks prior log odds plus log(1-q_first).')
    with (out/'paid.json').open('x') as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False, separators=(',', ':'))
        stream.write('\n')
    return report, {'rank_receipts.npz':compressed, **{n:d.digest(out/n) for n in ('paid.json','paid_first.csv','paid_misses.csv')}}
