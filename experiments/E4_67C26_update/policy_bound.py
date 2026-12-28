"""C26-D2. A missing angle rules out clearance, never collision or occlusion."""
import io
from pathlib import Path
import sys
from time import perf_counter_ns
import zipfile

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked
from experiments.E4_67C22_segment import essential, renew, retain, segment as seg
from experiments.E4_67C23_relation import dispatch
from . import policy as p

ARMS = ('plan', 'gated', 'prefix', 'minimum', 'interval')
CLOCKS = ('incidence', 'prefix', 'minimum', 'interval')


def interval_cover(bits, theta):
    """Right endpoints solve interval stabbing only when every nonempty column is contiguous."""
    require(bits.dtype == bool and theta.shape == (len(bits),) and np.isfinite(theta).all(),
            'angle matrix')
    order = np.argsort(theta, kind='stable')
    x = bits[order]
    count = x.sum(0)
    low = x.argmax(0)
    high = len(bits)-1-x[::-1].argmax(0)
    broken = np.flatnonzero((count > 0) & (high-low+1 != count))
    if len(broken) or (count == 0).any():
        return np.empty(0, int), broken
    left = np.full(len(bits), -1)
    np.maximum.at(left, high, low)
    chosen = order[seg.cover.stab(left)]
    require(bits[chosen].any(0).all(), 'interval cover')
    return chosen, broken


def proposals(bits, theta):
    """No response, model prediction, archive row number or future is available here."""
    begin = perf_counter_ns()
    feasible = bits.any(0).all()
    # Distance-free geometry has an empty cover for an empty active mask.
    prefix = int(bits.argmax(0).max(initial=-1)+1) if feasible else -1
    t1 = perf_counter_ns()
    minimum = essential.minimum(bits) if feasible else np.empty(0, int)
    t2 = perf_counter_ns()
    interval, broken = interval_cover(bits, theta)
    t3 = perf_counter_ns()
    if feasible:
        require(len(minimum) <= prefix and bits[:prefix].any(0).all()
                and (not prefix or not bits[:prefix-1].any(0).all()), 'prefix proof')
        require(len(broken) or len(interval) == len(minimum), 'interval optimum')
    prices = [prefix, len(minimum) if feasible else -1]
    return prices, minimum, interval, broken, [t1-begin, t2-t1, t3-t2]


def select(k, prefix, minimum, interval):
    """One request per arm. Empty coverage still pays one ray before physical verification."""
    empty = np.empty(0, int)
    if prefix < 0:
        return dict(plan=np.arange(k), gated=empty, prefix=empty, minimum=empty, interval=empty)
    if prefix == 0:
        minimum = interval = np.array([0])
    return dict(plan=np.arange(k), gated=np.arange(k) if prefix <= k else empty,
                prefix=np.arange(max(1, prefix)) if prefix <= k else empty,
                minimum=minimum if len(minimum) <= k else empty,
                interval=interval if len(interval) <= k else empty)


def schedule(axes, active, columns):
    n = len(active)
    price = np.empty((n, 2), int)
    timing = np.empty((n, len(CLOCKS)), np.int64)
    invalid, holes = [], []
    plans = {f'{k}_{arm}': np.full((n, k), -1, int) for k in p.BUDGETS for arm in ARMS}
    for t, (axis, packed, cols) in enumerate(zip(axes, active, columns, strict=True)):
        begin = perf_counter_ns()
        mask = np.unpackbits(packed, count=len(renew.grid())).astype(bool)
        bits = dispatch.incidence(tuple(axis), cols, mask)
        theta = seg.b.THETA[cols]
        timing[t, 0] = perf_counter_ns()-begin
        prices, best, angular, bad, elapsed = proposals(bits, theta)
        price[t] = prices
        timing[t, 1:] = elapsed
        if len(bad):
            invalid.extend((t, int(cell)) for cell in np.flatnonzero(mask)[bad])
        holes.append(int((~bits.any(0)).sum()))
        for k in p.BUDGETS:
            for arm, slots in select(k, prices[0], best, angular).items():
                require(len(slots) <= k and len(np.unique(slots)) == len(slots)
                        and (not len(slots) or arm == 'plan' or bits[slots].any(0).all()),
                        'invalid subplan')
                plans[f'{k}_{arm}'][t, :len(slots)] = slots
    # No selective omission or substitute algorithm if an interval assumption fails.
    if invalid:
        for k in p.BUDGETS:
            del plans[f'{k}_interval']
    diagnostics = dict(price=price, timing_ns=timing, holes=np.array(holes),
                       noninterval=np.array(invalid, int).reshape(-1, 2))
    return plans, diagnostics


def read_selected(member, slots):
    """Decode chosen triples only. ZIP decompression and hashing have additional I/O costs."""
    require(np.lib.format.read_magic(member) == (1, 0), 'NPY version')
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
    require(shape == (len(slots), 64, 3) and dtype == np.dtype('<f8') and not fortran
            and slots.dtype.kind == 'i' and ((slots >= -1) & (slots < 64)).all(), 'second layout')
    offset, width = member.tell(), 3*dtype.itemsize
    for row, request in enumerate(slots):
        keep = np.sort(request[request >= 0])
        require((np.diff(keep) > 0).all(), 'duplicate charge')
        xyz = np.empty((len(keep), 3), dtype)
        for t, col in enumerate(keep):
            member.seek(offset+(64*row+int(col))*width)
            xyz[t] = np.frombuffer(member.read(width), dtype=dtype, count=3)
        require(np.isfinite(xyz).all(), 'unusable measurement')
        yield keep, xyz


def replay(source, axes, data, plans):
    blob = _checked(source/'decisions.npz', check(source, p.D3)['decisions'])
    answers = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for key, slots in plans.items():
            state = np.full(len(slots), 'UNKNOWN')
            proof = np.full((len(slots), 3), np.nan)
            for f, scene in enumerate(p.SCENES):
                ids = np.flatnonzero(data['index'][:, 0] == f)
                require(np.array_equal(data['index'][ids, 2], np.arange(len(ids))), 'branch identity')
                with archive.open(scene+'_near_renew__xyz.npy') as member:
                    for n, (keep, xyz) in zip(ids, read_selected(member, slots[ids]), strict=True):
                        if not len(keep):
                            continue
                        r = data['index'][n, 1]
                        j = data['rows'][r, 2]
                        require(data['grant'][f, r] and data['first'][f, r] == 'UNKNOWN',
                                'unlicensed second')
                        state[n], proof[n] = seg.verify(tuple(axes[n]), j, .75, .625,
                            data['columns'][n, keep], xyz, data['active'][n])
            require(np.array_equal(np.isfinite(proof).all(1), (slots >= 0).any(1)), 'proof charge')
            answers[key], answers[key+'_proof'] = state, proof
    return answers


def paired(plan, state, paid):
    """Losses include withheld rejections, even when the whole brake is safe."""
    require(plan.shape == state.shape == paid.shape
            and (paid | (state == 'UNKNOWN')).all(), 'unpaid verdict')
    return {label.lower()+'_'+kind: int(mask.sum())
            for label in ('PASS', 'REJECT') for kind, mask in (
                ('lost', (plan == label) & (state != label)),
                ('gained', (plan != label) & (state == label)),
                ('lost_stopping', (plan == label) & ~paid))}


def latency(ns):
    ms = ns/1.e6
    return dict(median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                max_ms=float(ms.max()), over_125ms=int((ms > 125).sum()), rows=len(ns))


def score(start, data, plans, diag, answers, full, truth):
    result, traces, failed = {}, {}, False
    for k in p.BUDGETS:
        stats = {}
        for f, scene in enumerate(p.SCENES):
            ids = np.flatnonzero(data['index'][:, 0] == f)
            prefix, minimum = diag['price'][ids].T
            possible = (minimum >= 0) & (minimum <= k)
            ref = answers[f'{k}_plan'][ids]
            totals = dict(licensed=len(ids), angular_upper=int(possible.sum()),
                          impossible=int((~possible).sum()), holes=int((diag['holes'][ids] > 0).sum()),
                          prefix_upper=int(((prefix >= 0) & (prefix <= k)).sum()), policies={})
            loc = tuple(data['rows'][data['index'][ids, 1]].T)
            full_reply = full[scene+'_near_renew__state'][loc]
            for tag in ARMS:
                key = f'{k}_{tag}'
                if key not in plans:
                    require(tag == 'interval' and len(diag['noninterval']), 'missing arm')
                    continue
                cost = (plans[key][ids] >= 0).sum(1)
                use = cost > 0
                answer = answers[key][ids]
                require((cost <= k).all() and np.all((answer == full_reply) | (answer == 'UNKNOWN'))
                        and (~(answer == 'PASS') | possible).all(), 'budget or subset conflict')
                # p.physical charges the fixed base at k=0. Add each variable request once.
                report, state, actual = p.physical(start, data, truth, f, ids, use, answer, 0)
                report['columns'] += int(cost.sum())
                report.update(paired(ref, answer, use))
                backup_at = np.where(use, .75, .5)
                backup = truth['stopped'][f][loc][np.arange(len(ids)), np.searchsorted(
                    seg.TICKS, backup_at)+1]
                report.update(second_columns=int(cost.sum()), saved=int(k*len(ids)-cost.sum()),
                              identical_verdict=bool(np.array_equal(ref, answer)),
                              backup_min_gap=float(backup.min()),
                              full_reject_lost=int(((full_reply == 'REJECT') & (answer != 'REJECT')).sum()),
                              remaining_unknown=int((answer == 'UNKNOWN').sum()),
                              optimistic_but_unknown=int((possible & (answer == 'UNKNOWN')).sum()))
                require(report['columns'] == 648*416+189*64+int(cost.sum()), 'billing')
                failed |= any(report[name] for name in ('unsafe', 'normal_reject', 'invalid_backup',
                                                         'execution_penetrations', 'late'))
                traces[key+'_'+scene] = state
                traces[key+'_'+scene+'_actual'] = actual
                traces[key+'_'+scene+'_backup'] = backup
                totals['policies'][tag] = report
            stats[scene] = totals
        result[str(k)] = stats
    return result, traces, failed


def main(out, source, scored):
    start, prepared = p.prepare(source, scored)
    data = {k: prepared[k] for k in ('rows', 'index', 'grant', 'first', 'columns', 'active')}
    del prepared
    rows = data['rows'][data['index'][:, 1]]
    axes = start['axes'][tuple(rows[:, :2].T)]
    plans, diag = schedule(axes, data['active'], data['columns'])
    pins = dict(parent=p.D3, history=p.HISTORY)
    pins['prefix'] = seg.d.seal(out/'prefix.npz', dict(axes=axes, **data))
    pins['dispatch'] = seg.d.seal(out/'dispatch.npz', dict(**plans, **diag))
    with np.load(io.BytesIO(_checked(out/'dispatch.npz', pins['dispatch'])), allow_pickle=False) as z:
        plans = {k: z[k] for k in plans}
    answers = replay(source, axes, data, plans)
    pins['answers'] = seg.d.seal(out/'answers.npz', answers)
    full = retain.read(source, 'decisions', [s+'_near_renew__state' for s in p.SCENES])
    truth = retain.read(source, 'scores', ('gap', 'last', 'stopped'))
    require(all(np.isfinite(v).all() for v in truth.values()), 'invalid truth')
    result, traces, failed = score(start, data, plans, diag, answers, full, truth)
    pins['traces'] = seg.d.seal(out/'traces.npz', dict(**traces, **truth))
    ns = diag['timing_ns']
    times = {tag: latency(ns[:, j]) for j, tag in enumerate(CLOCKS)}
    times.update({tag+'_with_incidence': latency(ns[:, 0]+ns[:, j])
                  for j, tag in enumerate(CLOCKS) if j})
    pins['summary'] = dump(out/'summary.json', dict(budgets=p.BUDGETS, scenes=p.SCENES,
        timings=times, noninterval_cells=len(diag['noninterval']),
        noninterval_rows=len(set(diag['noninterval'][:, 0])), results=result))
    require(not failed, 'physical failures, inspect traces')
    dump(out/'done.json', pins)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
