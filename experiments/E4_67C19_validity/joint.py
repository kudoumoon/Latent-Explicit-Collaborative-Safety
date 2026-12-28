"""C19-G. One frozen choice for all three futures, under a common motion bound."""
from pathlib import Path
import sys

import numpy as np

from wms.arrival_certificate import extremum
from wms.review_value import inclusion_by_group
from wms.safemove import require
from wms.spatial import Body, EPS
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import replay
from experiments.E4_67C18_validity import clearance, renewal, stress, timed
from . import expiry, transfer, value

PIN = '632adfab0558d56d8f7e279c3b91ae41bdc67d5071027f9d8f9707e8050b9d8d'
V = expiry.V
AGE = expiry.AGES[1]


def ideal_row():
    slope = (np.arange(416)-207.5)/(d.K[0, 0]/2)
    angles = np.concatenate([np.arctan(slope)+np.deg2rad(a) for a in (-20., 20.)])
    return np.column_stack((4.5*np.sin(angles), 4.5*np.cos(angles)-.3, np.ones(832)))


def existing(folder, a):
    _, _, entries = stress.inputs(folder)
    v, u = np.indices((60, 80))
    points = []
    for i, entry in enumerate(entries):
        obs = _npz(folder/f'{i:03d}.npz', entry['obs'], ('dep', 'old', 'axes', 'loc'))
        xyz = d.unproject((u+.5)*832/80-.5, (v+.5)*480/60-.5, obs['dep'][8], a['pose'][i])
        require(np.array_equal(obs['axes'], a['axes'][i]) and np.isfinite(xyz).all(),
                'registered depth')
        points.append(xyz)
    xyz = np.stack(points)
    hints, known, coverage = [], [], []
    cache = {}
    for i, axes in enumerate(a['axes']):
        x = xyz[i, :, :2] @ axes.T
        b = np.hypot(xyz[i, :, :2] @ np.column_stack((-axes[:, 1], axes[:, 0])).T,
                     np.maximum(0., abs(xyz[i, :, 2:3]-1.)-Body.half))
        for rate, bucket in [(V, known), (-V, hints)]:
            costs = [extremum(x, b, length, rate)[0].min(0)+AGE*rate for length in d.LENGTHS]
            bucket.append(np.stack(costs, axis=-1) < timed.R)
        for axis in axes:
            if tuple(axis) not in cache:
                cache[tuple(axis)] = expiry.limits(axis, ideal_row())[1][:, -1] > AGE
        coverage.append(np.stack([cache[tuple(axis)] for axis in axes]))
    return np.stack(known), np.stack(hints), np.stack(coverage)


def select(a, forecast, pred, known, hints, coverage):
    m = ~known
    row = lambda x: x.sum((1, 2))
    h = pred['H_risk']
    scores = dict(random=np.zeros(len(h)), coarse=row(m & hints),
                  old=row(m & a['old'].any(2)), possible=row(m),
                  risk=row(h), conflict=renewal.conflict(a['base'], h),
                  gate=clearance.prompts(a, pred)['H'].any((1, 2)).astype(float))
    for name, z in forecast.items():
        q, r = np.moveaxis(z, -1, 0)
        block, normal = m*q*r, (m & coverage)*q*(1.-r)
        for label, s in [('danger', block), ('free', normal), ('both', block+normal), ('q', q)]:
            scores[label+'_'+name] = row(s)
    return {k: inclusion_by_group(v, value.FAMILY, 18) for k, v in scores.items()}


def frontier(gains, groups, budget):
    """For each exact number of added rejections, store max certified passes."""
    total = {0: 0}
    for group in np.unique(groups):
        arm = gains[groups == group]
        dp = [{} for _ in range(budget+1)]
        dp[0][0] = 0
        for i, (x, y) in enumerate(arm.tolist()):
            for j in range(min(budget, i+1), 0, -1):
                for b, p in dp[j-1].items():
                    dp[j][b+x] = max(dp[j].get(b+x, -1), p+y)
        merged = {}
        for b, p in total.items():
            for x, y in dp[-1].items():
                merged[b+x] = max(merged.get(b+x, -1), p+y)
        total = merged
    require(total, 'impossible budget')
    best, kept = -1, []
    for x, y in sorted(total.items(), reverse=True):
        if y > best:
            kept.append([x, y])
            best = y
    return kept


def summarize(base, updated, plans, gaps):
    gains = np.stack([((base == 'UNKNOWN') & (updated == v)).sum((1, 2))
                      for v in ('REJECT', 'PASS')], -1)
    results = {}
    for k, weight in plans.items():
        g = gains*weight[:, None]
        results[k] = dict(cost=float(weight.sum()), extra=g.sum(0).tolist(),
                          family=g.reshape(3, 36, 2).sum(1).tolist(), worlds={})
    for j, scenario in enumerate(timed.SCENARIOS):
        gap = gaps[:, j].reshape(base.shape)
        y = np.where(gap < -EPS, 'PENETRATION', np.where(gap > EPS, 'FREE', 'CONTACT'))
        for v in (base, updated):
            require(not (((y == 'PENETRATION') & (v == 'PASS'))
                         | ((y != 'PENETRATION') & (v == 'REJECT'))).any(), 'wrong dynamic proof')
        for k, w in plans.items():
            table = {}
            for label in d.Y:
                for state in d.OUTCOMES:
                    prob = w[:, None, None]*(updated == state)+(1.-w[:, None, None])*(base == state)
                    table[label+'_'+state] = float(prob[y == label].sum())
            require(abs(sum(table.values())-base.size) < 1.e-8, 'denominator')
            results[k]['worlds'][scenario] = table
    return dict(policies=results, frontier=frontier(gains, value.FAMILY, 18),
                initial=int((base == 'REJECT').sum()), actions=base.size)


def main(out, folder, scored, learned, proof):
    a = replay.load(scored, value.SCORED, 'observed')
    pred = replay.load(scored, value.SCORED, 'requests')
    forecasts = replay.load(learned, transfer.LEARN, 'forecast')
    known, hints, coverage = existing(folder, a)
    plans = select(a, forecasts, pred, known, hints, coverage)
    plans.update(full=np.ones(108), skip=np.zeros(108))
    first = d.seal(out/'requests.npz', dict(**plans, known=known, hints=hints, coverage=coverage))
    require(check(proof, PIN)['parent'] == stress.PANEL, 'E2r')
    key = 'wide_decisions'
    reply = replay.load(proof, PIN, 'estimates', (key,))[key][1, ..., -1]
    require(not ((reply == 'PASS') & (~coverage | known)).any(), 'inconsistent proof')
    base = np.where(known, 'REJECT', 'UNKNOWN')
    updated = np.where(known, base, reply)
    second = d.seal(out/'decisions.npz', dict(base=base, updated=updated))
    _, gaps, _ = timed.truth(folder, a)
    result = summarize(base, updated, plans, gaps)
    result.update(ideal_free=int(coverage.sum()), possible=int(hints.sum()))
    dump(out/'done.json', dict(learned=transfer.LEARN, proof=PIN, estimates=value.SCORED,
                               requests=first, decisions=second,
                               summary=dump(out/'summary.json', result)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
