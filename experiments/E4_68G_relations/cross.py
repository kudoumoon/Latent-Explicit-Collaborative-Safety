"""Cross sealed G6 ticket pools with three frozen reply models. Offline scoring only.

python -B -m experiments.E4_68G_relations.cross OUT TARGET REPLIES PRIOR LIKEDIR POST1 POST2 POST3

Each ticket independently updates the same early prior. No combined likelihood, extra
query, outcome-based choice or action permission. Arms and POST arguments are in
hy, depth, table order. The shared geometry pool has three original assignments.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as f
from .feedback import digest, seal
from .posterior import METHODS, expected, update
from .switches import PRIOR, REPLIES, TARGETS, paid_arrays, read_train
from .tickets import POST, confirm

ARMS = ('hy', 'depth', 'table')
POOLS = ('geometry', *ARMS)
LIKE = 'bb5d76ac4ec47d55acd332fb5f175c40eb507169bd4a4f7395b8f0f474f510aa'


def verify_run(run, arm, path, pins, prior, code, gap, center):
    receipt = json.loads((run/'done.json').read_bytes())
    f.check(receipt['predictions'] == digest(path) == pins[path.name]
            and receipt['targets'] == TARGETS and receipt['replies'] == REPLIES,
            'crossed G6 inputs')
    with np.load(path, allow_pickle=False) as pred:
        f.check(np.array_equal(pred['risk'], prior), 'common G6 prior')
        like = np.asarray(pred['like'], dtype=float)
    records, books = confirm(run, receipt, arm, prior, like, code, gap)
    for method in METHODS:
        f.check((books[method]['center'] == center[:, None, :]).all(), 'center mismatch')
        for stage in ('first', 'one_of_four'):
            rows = [r for r in records if r['method'] == method and r['stage'] == stage]
            paid_arrays(rows, prior, like, code)
    return books, receipt['methods']


def pools_and_assignments(books):
    """All geometry arms must share physical observations, but not their use flags."""
    geometry = books[ARMS[0]]['geometry']
    for name in ARMS[1:]:
        for field in ('address', 'trigger', 'code', 'center', 'gap'):
            f.check(np.array_equal(geometry[field], books[name]['geometry'][field]),
                    'different physical geometry tickets')
    pools = dict(geometry=geometry)
    assigned = {'geometry': {'assigned_'+n: books[n]['geometry']['use'] for n in ARMS}}
    for n in ARMS:
        pools[n] = books[n]['value']
        assigned[n] = {'assigned': pools[n]['use']}
    return pools, assigned


def paid_tables(like, address):
    """Gather [history, ticket, action, state, code] only for confirmed addresses."""
    n, a, patches = like.shape[:3]
    f.check(address.shape == (n, f.FEE) and address.dtype.kind in 'iu'
            and ((address >= 0) & (address < patches)).all()
            and (np.diff(np.sort(address.astype(int), axis=1), axis=1) > 0).all(),
            'invalid paid addresses')
    return like[np.arange(n)[:, None, None], np.arange(a)[None, None, :], address[:, :, None]]


def plan(prior, local, assigned):
    """No labels, realized codes, gaps or after-purchase estimates enter selection."""
    n, a = prior.shape
    f.check(local.shape == (n, f.FEE, a, 2, 4) and (local > 0).all()
            and np.allclose(local.sum(-1), 1., rtol=0., atol=1.e-6), 'paid likelihood')
    gain = expected(prior.ravel(), local.swapaxes(1, 2).reshape(-1, f.FEE, 2, 4))
    gain = gain.reshape(n, a, f.FEE).swapaxes(1, 2)
    rank = np.arange(f.FEE)[None, :, None]
    rules = dict(first=np.broadcast_to(rank == 0, gain.shape),
                 chosen=rank == gain.argmax(1, keepdims=True),
                 uniform=np.full(gain.shape, 1./f.FEE))
    for key, weights in assigned.items():
        f.check(key not in rules and weights.shape == gain.shape and weights.dtype == bool
                and (weights.sum(1) == 1).all(), 'invalid assignment')
        rules[key] = weights
    return gain, rules


def estimates(prior, local, code):
    """Use each real code once or replace it with a constant code 0 on the same ticket."""
    p = np.broadcast_to(prior[:, None, :], code.shape).ravel()
    l = local.reshape(-1, 2, 4)
    observed = update(p, l, code.ravel()).reshape(code.shape)
    zero = update(p, l, np.zeros(code.size, dtype=int)).reshape(code.shape)
    return observed, zero


def mean_if(total, n):
    return float(total/n) if n else None


def risk(p, y, contact, scores):
    """All values are per action and ticket. Apply selection weights only after scoring."""
    warn, before = scores >= .5, p >= .5
    loss = (scores-y)**2
    return dict(loss=loss, gain=(p-y)**2-loss, missed=y & ~warn,
                false_free=~y & ~contact & warn, false_contact=contact & warn,
                recovered=y & ~before & warn, new_miss=y & before & ~warn,
                cleared_false=~y & before & ~warn, new_false=~y & ~before & warn)


def tally(w, metrics):
    # Fractional uniform counts are expectations under a single random ticket.
    n = float(w.sum())
    return dict(n=n, brier=mean_if((w*metrics['loss']).sum(), n),
                gain=mean_if((w*metrics['gain']).sum(), n),
                **{key: float((w*x).sum()) for key, x in metrics.items()
                   if key not in ('loss', 'gain')})


def by_parent(x):
    """Each group comprises three histories. Keep group order and every candidate."""
    return x.reshape(x.shape[0]//3, -1).sum(1)


def summary(w, y, contact, measured, zero, gain):
    # The expectation over the four scores is NOT the loss of their mean probability.
    result = tally(w, measured)
    result.update(block=float((w*y).sum()), contact=float((w*contact).sum()),
                  free=float((w*~(y | contact)).sum()), zero=tally(w, zero),
                  expected=mean_if((w*gain).sum(), result['n']),
                  actual_over_zero=mean_if((w*(zero['loss']-measured['loss'])).sum(), result['n']))
    return result


def groups(w, measured, zero):
    n = by_parent(w)
    f.check((n > 0).all(), 'empty parent')
    return dict(brier=(by_parent(w*measured['loss'])/n).tolist(),
                zero_brier=(by_parent(w*zero['loss'])/n).tolist(),
                **{k: by_parent(w*measured[k]).tolist()
                   for k in ('missed', 'false_free', 'false_contact')})


def strata(w, measured, zero, y, book):
    """Strata describe the selected real ticket, never the synthetic zero reply."""
    code, gap, center = (book[k] for k in ('code', 'gap', 'center'))
    residual = y & ~center & ((code & 1) == 0)
    masks = dict(r0=code == 0, nonzero=code != 0, gap=gap, no_gap=~gap,
                 r0_gap=(code == 0) & gap, residual=residual, residual_gap=residual & gap)
    report = {}
    for key, flag in masks.items():
        mass = w*flag
        n = float(mass.sum())
        report[key] = dict(n=n, block=float((mass*y).sum()),
                           missed=float((mass*measured['missed']).sum()),
                           gain=mean_if((mass*measured['gain']).sum(), n),
                           actual_over_zero=mean_if((mass*(zero['loss']-measured['loss'])).sum(), n))
    return report


def contrast(x):
    """Positive if the second policy lowered error. Each candidate contributes once."""
    means = by_parent(x)/(3*x.shape[1])
    return dict(mean=float(x.mean()), parents=means.tolist(),
                better=int((x > 0).sum()), worse=int((x < 0).sum()), tie=int((x == 0).sum()))


def evaluate(prior, y, contact, book, local, assigned):
    gain, rules = plan(prior, local, assigned)
    post, fixed = estimates(prior, local, book['code'])
    p, y, contact = (x[:, None, :] for x in (prior, y, contact))
    observed, zero = (risk(p, y, contact, x) for x in (post, fixed))
    result = {}
    for key, w in rules.items():
        stats = summary(w, y, contact, observed, zero, gain)
        stats['parents'] = groups(w, observed, zero)
        stats['strata'] = strata(w, observed, zero, y, book)
        result[key] = stats

    # Keep EVERY candidate for the trigger-only comparison. The others retain the prior.
    trig = book['trigger'][:, :1, None] == np.arange(prior.shape[1])[None, None, :]
    first = rules['first']
    for key, mask in (('trigger', trig), ('others', ~trig)):
        result['first'][key] = summary(first*mask, y, contact, observed, zero, gain)
    only, only_zero = (risk(p, y, contact, np.where(trig, x, p)) for x in (post, fixed))
    result['trigger_only'] = summary(first, y, contact, only, only_zero, gain*trig)
    result['trigger_only']['parents'] = groups(first, only, only_zero)

    loss = observed['loss']
    first_loss, random_loss, selected_loss = loss[:, 0], loss.mean(1), (loss*rules['chosen']).sum(1)
    result['decomposition'] = dict(first_to_uniform=contrast(first_loss-random_loss),
                                   uniform_to_chosen=contrast(random_loss-selected_loss),
                                   first_to_chosen=contrast(first_loss-selected_loss))
    result['chosen']['rank_counts'] = rules['chosen'].sum((0, 2)).tolist()
    result['chosen']['same_as'] = {k: int((rules['chosen'] & w).sum())
                                  for k, w in assigned.items()}
    return result, gain, post, fixed


def check_original(result, receipt, assignment):
    """The two diagonal policies must reproduce each original G6 replay."""
    for key, stage in [('first', 'first'), ('chosen', 'one_of_four')]:
        observed, source = result[key], receipt[stage]
        original = source['updates']['posterior']
        for field in ('n', 'block', 'free', 'contact', 'brier', 'missed', 'false_free',
                      'false_contact', 'recovered', 'new_miss', 'new_false', 'cleared_false'):
            f.check(abs(observed[field]-original[field]) < 1.e-12, 'G6 metric mismatch')
        f.check(abs(observed['expected']-source['expected_mean']) < 1.e-12 and
                abs(observed['gain']-source['realized_mean']) < 1.e-12, 'G6 value mismatch')
        for field in ('brier', 'missed', 'false_free', 'false_contact'):
            f.check(np.allclose(observed['parents'][field], [v[field] for v in original['parents']],
                                atol=1.e-12, rtol=0.), 'G6 parent mismatch')
    f.check(result['chosen']['same_as'][assignment] == result['chosen']['n'],
            'G6 original choice mismatch')


def crossed(p, y, contact, books, forecasts, receipts):
    """Consume one dense forecast at a time. Keep only the validated paid cells."""
    pools, assigned = pools_and_assignments(books)
    result = {name: {} for name in POOLS}
    # Private archive axes [pool, conditioner, history, ticket, action].
    # All rank arrays are 1-based. Histories, action IDs and patch IDs are 0-based.
    shape = (len(POOLS), len(ARMS), len(p), f.FEE, p.shape[1])
    cases = dict(pools=np.array(POOLS), arms=np.array(ARMS), prior=p, block=y,
                 contact=contact, center=pools['geometry']['center'][:, 0],
                 like=np.empty((*shape, 2, 4)), gain=np.empty(shape),
                 posterior=np.empty(shape), zero=np.empty(shape))
    for key in ('address', 'trigger', 'code', 'gap'):
        cases[key] = np.stack([pools[name][key] for name in POOLS])
    for method in METHODS:
        cases[method+'_rank'] = np.stack([
            books[arm][method]['use'].argmax(1).astype(np.uint8)+1 for arm in ARMS])
    for c, arm in enumerate(ARMS):
        like = forecasts(arm)
        for i, name in enumerate(POOLS):
            book = pools[name]
            local = paid_tables(like, book['address'])
            stats, gain, post, zero = evaluate(p, y, contact, book, local, assigned[name])
            if name == 'geometry':
                check_original(stats, receipts[arm]['geometry'], 'assigned_'+arm)
            elif name == arm:
                check_original(stats, receipts[arm]['value'], 'assigned')
            result[name][arm] = stats
            for key, x in [('like', local), ('gain', gain), ('posterior', post), ('zero', zero)]:
                cases[key][i, c] = x
        del like
    cases['chosen_rank'] = cases['gain'].argmax(3).astype(np.uint8)+1
    return result, cases


def main(out, target, replies, prior, likedir, post1, post2, post3):
    f.check(digest(prior) == PRIOR and digest(likedir/'done.json') == LIKE, 'forecast edition')
    pins = json.loads((likedir/'done.json').read_bytes())
    f.check(pins['prior'] == PRIOR, 'prior edition')
    y, code, gap = read_train(target, replies)
    with np.load(target, allow_pickle=False) as t, np.load(replies, allow_pickle=False) as b:
        contact, center = t['contact'], b['center']
    f.check(all(x.shape == y.shape and x.dtype == bool for x in (contact, center, y))
            and contact.sum() == 4 and not (contact & y).any(), 'F3 label roster')
    with np.load(prior, allow_pickle=False) as base:
        p = base['risk'].astype(float)
    books, receipts = {}, {}
    for n, run in zip(ARMS, (post1, post2, post3), strict=True):
        books[n], receipts[n] = verify_run(run, n, likedir/(n+'.npz'), pins['files'],
                                          p, code, gap, center)

    # The full offline reply bank is only needed to verify G6 receipts.
    del code, gap

    def forecasts(arm):
        path = likedir/(arm+'.npz')
        f.check(digest(path) == pins['files'][path.name], 'forecast changed')
        with np.load(path, allow_pickle=False) as x:
            return np.asarray(x['like'], dtype=float)

    results, cases = crossed(p, y, contact, books, forecasts, receipts)
    base = risk(p, y, contact, p)
    before = tally(np.ones_like(y), base)
    before['parents'] = groups(np.ones_like(y), base, base)
    before['unhinted_block'] = int((y & ~center).sum())
    out.mkdir(parents=True, exist_ok=True)
    file = out/'cases.npz'
    with open(file, 'xb', opener=lambda name, mode: os.open(name, mode, 0o600)) as stream:
        np.savez_compressed(stream, **cases)
    seal(out, targets=TARGETS, replies=REPLIES, prior=PRIOR, likelihood=LIKE,
         predictions={n: pins['files'][n+'.npz'] for n in ARMS}, purchases=POST,
         files={file.name: digest(file)}, before=before, results=results,
         scope='F3 train post hoc, no new purchases. Single updates only. Uniform averages losses '
               'and counts. Gain = prior minus actual loss. actual_over_zero = fixed R0 minus '
               'actual loss. Parent arrays are in F3 order. Residual = BLOCK with no center '
               'or selected hit. No action executed.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
