"""C21-D. Minimum ideal ray requirements before reading selected ranges."""
from functools import lru_cache
from pathlib import Path
import json
import sys

import numpy as np

from wms.review_certificate import Raster
from wms.safemove import require
from wms.spatial import Body, EPS
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked, _npz
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import replay
from experiments.E4_67C18_validity import clearance, timed
from experiments.E4_67C19_validity import expiry, value
from . import dynamic as b, static as c

W = 832
THETA = np.arctan((np.arange(W)-415.5)/d.K[0, 0])
BITS = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(bool)
B_PIN = '139c538a367d423bed94b81d62c80e1d379db58b3337df73a98ce6c58775a26c'
C_PIN = 'e9c86a993ad00886bbf19e7d14e630c5270abb8f12a0f0e52be377365338ad26'


def endpoints(raster, active, order):
    """Only the tightest interval at each right endpoint matters."""
    pix = np.argsort(order)[raster.pixel]
    low = np.full(raster.count, len(order), int)
    high = np.full(raster.count, -1, int)
    np.minimum.at(low, raster.cell, pix)
    np.maximum.at(high, raster.cell, pix)
    size = np.bincount(raster.cell, minlength=raster.count)
    require(((size == 0) | (size == high-low+1)).all(), 'non-contiguous angles')
    low[raster.origin], high[raster.origin] = 0, len(order)-1
    valid = active & (high >= 0)
    left = np.full(len(order), -1, int)
    np.maximum.at(left, high[valid], low[valid])
    return left, int((active & ~valid).sum())


def stab(left):
    need = []
    last = -1
    for right in np.flatnonzero(left >= 0):
        if left[right] > last:
            last = int(right)
            need.append(last)
    return np.array(need, dtype=int)


@lru_cache(maxsize=24)
def fixed(axis, j):
    x, y, half = clearance.cover(axis, d.LENGTHS[j])
    return Raster.build(np.column_stack((x, y)), THETA, clearance.RADIUS-half-clearance.GUARD)


@lru_cache(maxsize=12)
def menu(orientation, age):
    axes = np.array(orientation).reshape(2, 2)
    order = np.argsort(THETA if age < 0 else b.THETA, kind='stable')
    constraints, lost = [], []
    for ax in axes:
        for j in range(3):
            if age < 0:
                raster = fixed(tuple(ax), j)
                active = np.ones(raster.count, bool)
            else:
                raster = b.incidence(tuple(ax))
                active = expiry.masks()[2][j, -1] <= age
            left, missing = endpoints(raster, active, order)
            constraints.append(left)
            lost.append(missing)
    constraints = np.stack(constraints)
    banks, prices = [], []
    for bits in BITS:
        columns = order[stab(np.max(constraints[bits], axis=0, initial=-1))]
        banks.append(columns)
        prices.append(W+1 if np.any(np.asarray(lost)[bits]) else len(columns))
    return banks, np.array(prices), lost


def opt(prices, weights, budget):
    valid = np.flatnonzero(prices <= budget)
    score = BITS[valid] @ weights
    return valid[np.lexsort((valid, prices[valid], -BITS[valid].sum(1), -score))[0]]


def complete(theta, chosen, n):
    selected = np.unique(chosen)
    require(len(selected) <= n <= len(theta), 'address quota')
    result = selected.tolist()
    gap = np.min(abs(theta[:, None]-theta[selected]), axis=1, initial=10.)
    gap[selected] = -1.
    while len(result) < n:
        idx = int(gap.argmax())
        result.append(idx)
        gap = np.minimum(gap, abs(theta-theta[idx]))
        gap[idx] = -1.
    return np.array(result)


def priorities(theta, axes, base, ids, pred):
    eligible = base.ravel() != 'PASS'
    yield 'cover', np.ones(6), []
    yield 'explicit', 1.+eligible.astype(float), []
    end = (axes[:, None]*np.array(d.LENGTHS)[None, :, None]).reshape(6, 2)
    query = np.arctan2(end[:, 0], end[:, 1]+.3)
    column = lambda x: abs(x[:, None]-theta).argmin(1)
    for mode in ('H', 'E', 'opposite_H'):
        risk = pred[mode+'_risk'].ravel()
        rank = pred[mode+'_rank']
        addr = np.take_along_axis(ids, rank, axis=1)
        center = np.arctan(((addr.ravel() % 26 + .5)*32-416)/d.K[0, 0])
        surface = column(center)
        alarm = column(query[risk >= .5])
        # A free-space proof can restore M if previously rejected, or resolve an unknown.
        weight = (1.-risk)*eligible
        if mode == 'H':
            yield 'free_H', weight, []
            yield 'alarm_H', weight, alarm
            yield 'address_H', weight, surface
        yield 'joint_'+mode, weight, np.union1d(surface, alarm)


def plans(inputs, times, budgets):
    choices, trace = {}, {}
    theta = THETA if times[0] < 0 else b.THETA
    for n in budgets:
        for k in range(W//n):
            cols = np.arange(k, W, W//n)
            choices[f'u{n}_{k}'] = np.tile(cols, (108, 1))
            if times[0] >= 0:
                choices[f'a{n}_{k}'] = np.tile(np.argsort(theta, kind='stable')[cols], (108, 1))
    for clock, age in enumerate(times):
        for i, (axes, base, ids, pred) in enumerate(inputs):
            banks, prices, lost = menu(tuple(axes.ravel()), age)
            trace.setdefault(f't{clock}_price', []).append(prices)
            trace.setdefault(f't{clock}_unreachable', []).append(lost)
            for name, w, wanted in priorities(theta, axes, base, ids, pred):
                prior = np.unique(np.asarray(wanted, int))
                for n in budgets[:2]:
                    key = f't{clock}_{name}_{n}'
                    idx = opt(prices, w, n-len(prior))
                    selected = np.union1d(prior, banks[idx])
                    trace.setdefault(key, []).append([idx, len(prior), prices[idx], len(selected)])
                    choices.setdefault(key, []).append(complete(theta, selected, n))
    for k, v in choices.items():
        v = np.asarray(v)
        require(v.shape[0] == 108 and np.all(np.diff(np.sort(v, axis=1), axis=1) > 0)
                and 0 <= v.min() and v.max() < W, 'measured quota')
        choices[k] = v
    return choices, {k: np.asarray(v) for k, v in trace.items()}


def unpack(axes, base, ids, pred):
    return [(ax, v, cells, {k: p[i] for k, p in pred.items()})
            for i, (ax, v, cells) in enumerate(zip(axes, base, ids, strict=True))]


def static_measure(depth, axes, cols):
    slopes = np.tan(THETA)
    values = np.zeros((108, 2, 3, 3))
    for i, pixels in enumerate(cols):
        sample = depth[i, pixels]
        require(np.isfinite(sample).all() and (sample > .05).all(), 'measured depths')
        dist = np.zeros(W)
        dist[pixels] = (sample-clearance.GUARD)*np.hypot(1., slopes[pixels])
        xyz = np.column_stack([slopes[pixels]*sample, sample-.3, 1.+.5*sample/d.K[1, 1]])
        require(np.max(abs(xyz[:, 2]-1.)) < Body.half, 'extrusion')
        for side, ax in enumerate(axes[i]):
            x = xyz[:, :2] @ ax
            y = xyz[:, :2] @ np.array([-ax[1], ax[0]])
            for j, length in enumerate(d.LENGTHS):
                gap = np.hypot(x-x.clip(0., length), y)-Body.radius
                hit = gap.min() < -EPS-clearance.GUARD
                missing = fixed(tuple(ax), j).possible(dist).sum()
                require(not (hit and not missing), 'opposed certificate')
                values[i, side, j] = [hit, missing, pixels[gap.argmin()]]
    return values


def summarize(y, before, result):
    proof = result != 'UNKNOWN'
    require(not (((result == 'PASS') & (y == 'PENETRATION')) |
                 ((result == 'REJECT') & (y != 'PENETRATION'))).any(), 'false certificate')
    actual = np.where(proof, result, before)
    v = clearance.metrics(y, before, actual)
    return dict(proof=clearance.metrics(y, before, result)['table'], retain=v['table'],
                fixes=v['fixes'], restored=v['recovered'], residual=v['unsafe'],
                additional=int((proof & (before == 'UNKNOWN')).sum()))


def dominance(full, part):
    require(not ((part != 'UNKNOWN') & (part != full)).any(), 'subset stronger than full')


def small(out, folder, source, prev):
    check(source, c.TRANSFER)
    meta = check(folder, c.PANEL)
    rows = json.loads(_checked(folder/'v3.json', meta['v3']))
    evidence, log, decisions, trace, starts = {}, {}, {}, {}, {}
    fields = tuple(tag+'_'+k for tag in ('H', 'E', 'opposite_H') for k in ('risk', 'rank'))
    for phase in c.PHASES:
        obs = replay.load(source, c.TRANSFER, 'observed', ('axes', 'ids', phase+'_base'))
        pred = replay.load(source, c.TRANSFER, phase+'_pred', fields)
        starts[phase] = obs[phase+'_base']
        data = unpack(obs['axes'], starts[phase], obs['ids'], pred)
        selected, proof = plans(data, (-1.,), (104, 208, 416, 832))
        log.update({phase+'__'+k: v for k, v in selected.items()})
        trace.update({phase+'__'+k: v for k, v in proof.items()})
    requested = d.seal(out/'requests.npz', log)
    plan = d.seal(out/'trace.npz', trace)
    lines = []
    for i, r in enumerate(rows):
        require(i == r['i'] and all(np.array_equal(r['decisions'][k], starts[k][i])
                                     for k in c.PHASES), 'panel order')
        fresh = _npz(folder/f'new{i:03d}.npz', r['audit'], ('fresh',))['fresh']
        lines.append(fresh[239])
    lines = np.stack(lines)
    cache = {}
    for name, cols in log.items():
        pin = cols.tobytes()
        if pin not in cache:
            cache[pin] = static_measure(lines, obs['axes'], cols)
        receipt = cache[pin]
        evidence[name] = receipt
        decisions[name] = np.where(receipt[..., 0] > 0, 'REJECT',
                                   np.where(receipt[..., 1] == 0, 'PASS', 'UNKNOWN'))
    for name, val in decisions.items():
        dominance(decisions[name.split('__')[0]+'__u832_0'], val)
    proof_pin = d.seal(out/'evidence.npz', evidence)
    final = d.seal(out/'decisions.npz', decisions)
    old = replay.load(prev, C_PIN, 'readings', ('half', 'quarter', 'full'))
    comparison = {}
    for k, n in [('half', 416), ('quarter', 208), ('full', 832)]:
        before = c.outcome(old[k]['response'])
        after = decisions[f'full__u{n}_0']
        dominance(after, before)
        comparison[k] = int((before != after).sum())
    truth = json.loads(_checked(folder/'truth.json', meta['truth']))
    require(all(row['i'] == i for i, row in enumerate(truth)), 'label order')
    y = np.asarray([x['y'] for x in truth])
    results = {name: summarize(y, starts[name.split('__')[0]], x) for name, x in decisions.items()}
    return dict(inputs=[c.PANEL, c.TRANSFER, C_PIN], requests=requested, trace=plan,
                evidence=proof_pin, decisions=final), dict(
                    policies=results, changed_by_verifier=comparison, budgets=[104, 208, 416, 832],
                    menu=cost_report(trace, 'full__t0'))


def cost_report(trace, prefix):
    prices = trace[prefix+'_price']
    full = prices[:, -1]
    return dict(ideal_impossible=int((full > W).sum()),
                minimum_all=[int(x) for x in full[::36]],
                minmax_per_family=[[int(v.min()), int(v.max())] for v in full.reshape(3, 36)],
                individual_missing=int((trace[prefix+'_unreachable'] > 0).sum()))


def wide(out, scored, old, fresh, prev, planner=None):
    a = replay.load(scored, value.SCORED, 'observed', ('axes', 'ids'))
    p = replay.load(scored, value.SCORED, 'requests')
    initial = replay.load(prev, B_PIN, 'requests', ('coarse',))['coarse']
    before = np.where(initial > b.AGE, 'REJECT', 'UNKNOWN')
    require((before == 'REJECT').sum() == 105, 'initial')
    data = unpack(a['axes'], before, a['ids'], p)
    budgets = (208, 416, 832) if planner is None else (208, 832)
    if planner is None:
        selected, trace = plans(data, (b.AGE, 0.), budgets)
    else:
        selected, trace = planner(data, initial)
    requested = d.seal(out/'requests.npz', selected)
    plan = d.seal(out/'trace.npz', trace)
    archive = replay.load(old, expiry.SOURCE, 'measurement', ('wide', 'axes'))
    sync = replay.load(fresh, b.NEW, 'measurement', ('wide', 'axes'))
    require(np.array_equal(a['axes'], archive['axes']) and np.array_equal(a['axes'], sync['axes'])
            and np.array_equal(archive['wide'], sync['wide']), 'replicated scan')
    evidence, decisions, cache = {}, {}, {}
    for name, cols in selected.items():
        pin = cols.tobytes()
        if pin not in cache:
            cache[pin] = b.measure(archive['wide'], a['axes'], cols)
        receipt = cache[pin]
        evidence[name] = receipt
        for clk, sampled in [('past', -b.AGE), ('fresh', 0.)]:
            _, state, _ = b.read(initial, receipt[:2], sampled, 0.)
            decisions[clk+'__'+name] = state
        dominance(decisions['fresh__'+name], decisions['past__'+name])
        print(name, len(cache), flush=True)
    for name, state in decisions.items():
        dominance(decisions[name.split('__')[0]+'__u832_0'], state)
    proof_pin = d.seal(out/'evidence.npz', evidence)
    final = d.seal(out/'decisions.npz', decisions)
    gaps = replay.load(prev, B_PIN, 'scores', ('gaps',))['gaps']
    results = {}
    for name, x in decisions.items():
        outcomes = {}
        for j, scenario in enumerate(timed.SCENARIOS):
            gap = gaps[:, j].reshape(before.shape)
            y = np.where(gap < -EPS, 'PENETRATION', np.where(gap > EPS, 'FREE', 'CONTACT'))
            outcomes[scenario] = summarize(y, before, x)
        results[name] = dict(rejected=int((x == 'REJECT').sum()), passed=int((x == 'PASS').sum()),
                             unresolved=int((x == 'UNKNOWN').sum()), outcomes=outcomes)
    return dict(inputs=[value.SCORED, expiry.SOURCE, b.NEW, B_PIN], requests=requested, trace=plan,
                evidence=proof_pin, decisions=final), dict(policies=results, budgets=list(budgets),
                                                         menu=[cost_report(trace, f't{k}') for k in range(2)])


if __name__ == '__main__':
    task = {'static': small, 'dynamic': wide}[sys.argv[1]]
    directory = Path(sys.argv[2])
    seals, report = task(*map(Path, sys.argv[2:]))
    dump(directory/'done.json', dict(**seals, summary=dump(directory/'summary.json', report)))
