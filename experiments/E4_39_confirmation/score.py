"""Recompute D01 from the public scores, without constructing any room."""
import json
import math
from pathlib import Path

from experiments.E4_35_pose import calibration as cal, score


SEEDS = tuple(range(43501, 43561))
PER_LAYOUT = 102
TOTAL = PER_LAYOUT * len(SEEDS)


def upper95(events, n):
    """Exact one-sided binomial bound, counting affected layouts once each."""
    if not 0 <= events <= n or not n:
        raise ValueError('invalid binomial counts')
    if events == 0:
        return 1 - .05 ** (1 / n)
    if events == n:
        return 1.
    lo, hi = 0., 1.
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = math.fsum(math.comb(n, i) * p**i * (1-p)**(n-i) for i in range(events + 1))
        if cdf > .05:
            lo = p
        else:
            hi = p
    return hi


def slots():
    yield 'still', 1, None
    yield 'blank', 1, None
    for sign in (-1, 1):
        for group in cal.COMMANDS:
            for tick in range(17):
                yield group, sign, tick
        for group in cal.BOUNDARY + cal.NUISANCE + cal.CHANGES + cal.CONTROL[1:]:
            yield group, sign, None


def summarize(rows, seeds=SEEDS):
    """Scale counts only. E4.35 supplies all per-frame and sequence decisions."""
    n = len(seeds)
    if not n or n % 12 or len(set(seeds)) != n or len(rows) != n * PER_LAYOUT:
        raise ValueError('invalid panel size or duplicate layout')
    by_layout, pairs, clips = {}, [], []
    for pos, seed in enumerate(seeds):
        start = pos * PER_LAYOUT
        local = rows[start:start+PER_LAYOUT]
        for i, (r, (group, sign, tick)) in enumerate(zip(local, slots(), strict=True), start):
            world = 'O' if group == 'open' else ('L' if sign == -1 else 'R')
            expected = (i, seed, group, sign, tick, world, group in cal.FIXED)
            if tuple(r[k] for k in ('index', 'seed', 'group', 'sign', 'tick', 'history', 'fixed')) != expected:
                raise ValueError(f'wrong case at {i}')
        by_layout[seed] = score.compare([r for r in local if r['fixed']])
        for sign in (-1, 1):
            side = [r for r in local if r['sign'] == sign]
            for group in cal.COMMANDS:
                clip = [r for r in side if r['group'] == group]
                clips.append(dict(seed=seed, group=group, sign=sign,
                                  **{m: score.command_state(clip, m) for m in score.METHODS}))
            a, b = [next(r for r in side if r['group'] == g) for g in cal.CONTROL[-2:]]
            pairs.append(dict(seed=seed, sign=sign, **score.twins(a, b)))

    valid = [r for r in rows if r['fixed']]
    overall = score.compare(valid)
    main = overall['all']['main']
    affected = [seed for seed in seeds if by_layout[seed]['all']['main']['over_limit']]
    event = dict(affected=affected, count=len(affected), layouts=n, upper95=upper95(len(affected), n))
    blank = sum(r['group'] == 'blank' and r['main']['estimate'] is None for r in rows)
    gates = dict(no_excess=not main['over_limit'], no_error=not main['wrong_decisions'],
                 twins=len(pairs) == 2*n and all(p['passed'] for p in pairs), blank=blank == n)
    command_counts = {}
    for group in cal.COMMANDS:
        for sign in (-1, 1):
            items = [c for c in clips if c['group'] == group and c['sign'] == sign]
            key = f'{group}_{sign}'
            count = sum(c['main'] == 'FREE' for c in items)
            command_counts[key] = dict(free=count, n=len(items), minimum=11*n//12)
            gates[key] = count >= 11*n//12

    by_group = {}
    for group in cal.FIXED:
        part = [r for r in valid if r['group'] == group]
        by_group[group] = dict(pooled=score.compare(part), by_side={
            s: score.compare([r for r in part if r['sign'] == s]) for s in sorted({r['sign'] for r in part})})
        if group in cal.COMMANDS:
            continue
        minimum = n if group == 'still' else 22*n//12
        gates[group + '_coverage'] = sum(r['main']['estimate'] is not None for r in part) >= minimum
        if group in ('free', 'penetration', 'penetration_yaw'):
            gates[group + '_decision'] = sum(r['main']['decision'] == r['truth'] for r in part) >= minimum
    drift = [r for r in rows if r['group'] == 'sliding_texture']
    return dict(total=len(rows), fixed=len(valid), layouts=n, limits_m_deg=[score.E, score.ANGLE_E],
                overall=overall, by_layout=by_layout, by_group=by_group, commands=clips, pairs=pairs,
                texture_shift=[dict(index=r['index'], pose=r['pose'], apparent=r['main']['estimate'])
                               for r in drift],
                texture_errors=score.metrics(drift, 'main')['errors'], blank_unknown=blank,
                command_counts=command_counts, layout_excess=event, gates=gates, passed=all(gates.values()))


if __name__ == '__main__':
    import sys
    with Path(sys.argv[1]).open() as stream:
        rows = [json.loads(line) for line in stream]
    print(json.dumps(summarize(rows), allow_nan=False))
