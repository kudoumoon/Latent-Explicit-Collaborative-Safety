"""C26-D3. Offline serial credit by branch, never trading movement time for rays."""
import io
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.ray_extract import _checked
from experiments.E4_67C22_segment import retain, segment as seg
from . import policy as p, policy_bound as bound

RATE, CAP, SEED = 12, 16, 2603
SHARED = ('credit', 'reverse', 'shuffle')
ARMS = ('plan12', 'prefix12', *SHARED, 'plan16', 'prefix16')
FIELDS = ('step', 'before', 'issued', 'paid', 'after', 'insufficient')
D2_PREFIX = 'c4a51972ba43863750f16d7923f43d402b0a64bf664b667c18bfe1b3f32b8e15'


def order_for(n, tag):
    if tag == 'reverse':
        return np.arange(n)[::-1]
    if tag == 'shuffle':
        return np.random.Generator(np.random.PCG64(SEED)).permutation(n)
    return np.arange(n)


def ledger(prefix, tag):
    """One isolated branch and one arm. Step i may use only its own and past grants."""
    require(tag in ARMS and prefix.ndim == 1 and prefix.dtype.kind == 'i'
            and ((prefix >= -1) & (prefix <= 64)).all(), 'prefix request')
    order = order_for(len(prefix), tag)
    shared = tag in SHARED
    issue = CAP if tag in ('plan16', 'prefix16') else RATE
    book = np.empty((len(prefix), len(FIELDS)), int)
    remaining = 0
    for step, row in enumerate(order):
        before = remaining if shared else 0
        balance = before + issue
        # -1 denotes an uncoverable plan. Even then a prefix may prove rejection.
        length = int(prefix[row])
        cover = 0 <= length <= (CAP if shared else issue)
        short = shared and cover and length > balance
        buy = cover and not short and not tag.startswith('plan')
        paid = max(1, length) if buy else issue
        remaining = balance-paid
        book[row] = step, before, issue, paid, remaining, int(short)
    step, before, issued, spent, after, _ = book[order].T
    require(np.array_equal(step, np.arange(len(prefix))) and (after >= 0).all()
            and (before+issued == spent+after).all() and (spent >= 1).all()
            and (spent <= (CAP if shared else issue)).all(), 'per-request conservation')
    if shared:
        require(np.array_equal(after, np.cumsum(issued-spent))
                and np.array_equal(before[1:], after[:-1]), 'credit borrowed from future')
    else:
        require((before == 0).all(), 'independent carry')
    return book


def allocate(index, prefix):
    """Rows are stored in archive order. The ledger records their simulated order."""
    require(index.shape == (len(prefix), 3) and np.array_equal(np.unique(index[:, 0]),
            np.arange(len(p.SCENES))), 'branch index')
    books, plans = {}, {}
    for tag in ARMS:
        book = np.empty((len(index), len(FIELDS)), int)
        for f in range(len(p.SCENES)):
            ids = np.flatnonzero(index[:, 0] == f)
            require(np.array_equal(index[ids, 2], np.arange(len(ids))), 'request order')
            book[ids] = ledger(prefix[ids], tag)
        books[tag+'_book'] = book
        slots = np.arange(CAP)
        plans[tag] = np.where(slots < book[:, 3, None], slots, -1)
    return books, plans


def account(book, tag):
    step, _, issued, spent, after, short = book.T
    total = int(spent.sum())
    remaining = int(after[step.argmax()]) if tag in SHARED else int(after.sum())
    require(total+remaining == int(issued.sum()), 'branch budget')
    return dict(second_columns=total, issued=int(issued.sum()), unused=remaining,
                average=float(spent.mean()), peak=int(spent.max()), insufficient=int(short.sum()),
                below12=int((spent < RATE).sum()), above12=int((spent > RATE).sum()),
                saved_vs_plan12=int(RATE*len(book)-total), saved_vs_plan16=int(CAP*len(book)-total))


def score(start, data, books, plans, answers, truth, original):
    results, traces, problems = {}, {}, []
    for f, scene in enumerate(p.SCENES):
        ids = np.flatnonzero(data['index'][:, 0] == f)
        requests = data['rows'][data['index'][ids, 1]]
        loc = tuple(requests.T)
        use = np.ones(len(ids), bool)
        previous = answers['plan12'][ids]
        full = original[scene+'_near_renew__state'][loc]
        stopped = truth['stopped'][f][loc][:, np.searchsorted(seg.TICKS, .75)+1]
        lengths = np.array(seg.d.LENGTHS)[requests[:, 2]]
        gap = truth['gap'][f]
        y = np.where(gap < -seg.EPS, 'PENETRATION', np.where(gap > seg.EPS, 'FREE', 'CONTACT'))
        traces[scene+'_truth'] = y
        traces[scene+'_backup'] = stopped
        stats = {}
        for tag in ARMS:
            book = books[tag+'_book'][ids]
            answer = answers[tag][ids]
            charge = account(book, tag)
            require(np.array_equal((plans[tag][ids] >= 0).sum(1), book[:, 3])
                    and np.isfinite(answers[tag+'_proof'][ids]).all(), 'response or cost mismatch')
            # Every second observation is received at .75. Add its nonuniform charge separately.
            row, state, actual = p.physical(start, data, truth, f, ids, use, answer, 0)
            row['columns'] += charge['second_columns']
            require(row['columns'] == 648*416+189*64+charge['second_columns']
                    and row['second'] == len(ids), 'clock or billing drift')
            changed = answer != previous
            move = lengths*np.where(answer == 'PASS', 1., .875)
            row.update(charge)
            row.update(bound.paired(previous, answer, use))
            row.update(changed=int(changed.sum()), changed_requests=requests[changed].tolist(),
                       full_reject_lost=int(((full == 'REJECT') & (answer != 'REJECT')).sum()),
                       full_pass_lost=int(((full == 'PASS') & (answer != 'PASS')).sum()),
                       backup_min_gap=float(stopped.min()),
                       unsupported=int(((answer != full) & (answer != 'UNKNOWN')).sum()),
                       metres_vs_plan12=0. if tag == 'plan12' else float(row['metres']-stats['plan12']['metres']))
            faults = {key: row[key] for key in ('unsafe', 'normal_reject', 'execution_penetrations',
                                                 'late', 'invalid_backup', 'unsupported') if row[key]}
            if faults:
                problems.append(dict(scene=scene, arm=tag, counts=faults))
            key = scene+'_'+tag
            traces[key+'_state'] = state
            traces[key+'_actual'] = actual
            traces[key+'_changed'] = changed
            traces[key+'_metres'] = move
            stats[tag] = row
        results[scene] = dict(licensed=len(ids), policies=stats)
    return results, traces, problems


def main(out, source, scored):
    start, prepared = p.prepare(source, scored)
    data = {k: prepared[k] for k in ('rows', 'index', 'grant', 'first', 'columns', 'active')}
    del prepared
    rows = data['rows'][data['index'][:, 1]]
    axes = start['axes'][tuple(rows[:, :2].T)]
    pins = dict(parent=p.D3, history=p.HISTORY)
    pins['prefix'] = seg.d.seal(out/'prefix.npz', dict(axes=axes, **data))
    base, diag = bound.schedule(axes, data['active'], data['columns'])
    prefix = diag['price'][:, 0]
    books, plans = allocate(data['index'], prefix)
    for k in (RATE, CAP):
        require(np.array_equal(plans[f'plan{k}'][:, :k], base[f'{k}_plan']), 'fixed anchor')
        possible = (prefix >= 0) & (prefix <= k)
        require(np.array_equal(plans[f'prefix{k}'][possible, :k], base[f'{k}_prefix'][possible]),
                'D2 prefix drift')
    pins['dispatch'] = seg.d.seal(out/'dispatch.npz', dict(requests=rows, index=data['index'],
        prefix=prefix, fields=np.array(FIELDS), **books, **plans))
    with np.load(io.BytesIO(_checked(out/'dispatch.npz', pins['dispatch'])), allow_pickle=False) as z:
        plans = {key: z[key] for key in plans}
        books = {key: z[key] for key in books}
    # Precommitted purchases only. Hidden columns cannot affect replay or credit.
    answers = bound.replay(source, axes, data, plans)
    pins['answers'] = seg.d.seal(out/'answers.npz', answers)
    original = retain.read(source, 'decisions', [s+'_near_renew__state' for s in p.SCENES])
    truth = retain.read(source, 'scores', ('gap', 'last', 'stopped'))
    require(all(np.isfinite(v).all() for v in truth.values()), 'invalid truth')
    results, traces, problems = score(start, data, books, plans, answers, truth, original)
    pins['traces'] = seg.d.seal(out/'traces.npz', dict(**traces, **truth))
    pins['summary'] = dump(out/'summary.json', dict(results=results, issues=problems,
        scenes=p.SCENES, arms=ARMS, shared=SHARED, fields=FIELDS, rate=RATE, cap=CAP,
        seed=SEED, d2_prefix=D2_PREFIX, same_prefix_bytes=pins['prefix'] == D2_PREFIX))
    if problems:
        print('Execution or evidence issue. See summary.json and traces.npz.', flush=True)
    dump(out/'done.json', dict(**pins, physical_checks_passed=not problems))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
