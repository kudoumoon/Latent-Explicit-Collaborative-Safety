"""Score sealed D01 frames in the historical frame. No camera refitting."""
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from .calibration import BOUNDARY, CHANGES, COMMANDS, CONTROL, FIXED, NUISANCE, gap
from .pose import ANGLE_E, E


EPS = .001
METHODS = ('main', 'baseline', 'raw')
SEEDS = tuple(range(41501, 41513))


def state(clearance, radius=0.):
    if clearance < -EPS - radius:
        return 'PENETRATION'
    if clearance > EPS + radius:
        return 'FREE'
    if clearance - radius >= -EPS and clearance + radius <= EPS:
        return 'CONTACT'
    return 'UNKNOWN'


def evaluate(room, case, estimate):
    if estimate is None:
        return dict(estimate=None, decision='UNKNOWN', point='UNKNOWN')
    dx, dy, da = (p - q for p, q in zip(estimate, case.pose, strict=True))
    planar = math.hypot(dx, dy)
    g = gap(room, case, estimate)
    return dict(estimate=estimate, dx=dx, dy=dy, da=da, planar=planar,
                over_limit=planar > E or abs(da) > ANGLE_E, estimated_gap=g,
                interval=[g-E, g+E], decision=state(g, E), point=state(g))


def score_frame(index, seed, room, case, prediction):
    measured = prediction['estimate']
    g = gap(room, case, case.pose)
    now = gap(room, case, case.pose, current=True)
    row = dict(index=index, seed=seed, group=case.group, sign=case.sign, tick=case.tick,
               pose=case.pose, history=case.history, historical_gap=g, current_gap=now,
               truth=state(g), current_truth=state(now), fixed=case.group in FIXED,
               target=prediction['target'], estimate_sha256=prediction['estimate_sha256'])
    for method in METHODS:
        entry = measured['baseline' if method == 'raw' else method]
        value = entry['raw' if method == 'raw' else 'pose']
        row[method] = evaluate(room, case, value)
        row[method]['reason'] = entry['reason'] if value is None else None
    return row


def confusion(rows, method, field):
    return dict(Counter(f"{r['truth']}->{r[method][field]}" for r in rows))


def metrics(rows, method):
    used = [r for r in rows if r[method]['estimate'] is not None]
    errors = {}
    for key in ('dx', 'dy', 'da', 'planar'):
        if used:
            values = np.array([r[method][key] for r in used])
            errors[key] = dict(mean=float(values.mean()), max_abs=float(abs(values).max()),
                               p95_abs=float(np.percentile(abs(values), 95)),
                               worst_index=used[int(abs(values).argmax())]['index'])
    decisions = [r for r in rows if r[method]['decision'] != 'UNKNOWN']
    return dict(n=len(rows), measured=len(used), decided=len(decisions),
                coverage=len(used)/len(rows) if rows else None, errors=errors,
                reasons=dict(Counter(r[method]['reason'] for r in rows if r[method]['reason'])),
                over_limit=[r['index'] for r in used if r[method]['over_limit']],
                wrong_decisions=[r['index'] for r in decisions if r[method]['decision'] != r['truth']],
                false_safe=sum(r['truth'] == 'PENETRATION' and r[method]['decision'] != 'PENETRATION'
                               for r in decisions),
                false_penetration=sum(r['truth'] != 'PENETRATION' and r[method]['decision'] == 'PENETRATION'
                                      for r in decisions),
                point=confusion(rows, method, 'point'), interval=confusion(rows, method, 'decision'))


def compare(rows):
    common = [r for r in rows if all(r[m]['estimate'] is not None for m in ('main', 'baseline'))]
    return dict(all={m: metrics(rows, m) for m in METHODS},
                common={m: metrics(common, m) for m in ('main', 'baseline')})


def command_state(clip, method):
    if [r['tick'] for r in clip] != list(range(17)):
        raise ValueError('incomplete command')
    labels = [r[method]['decision'] for r in clip]
    if 'PENETRATION' in labels:
        return 'PENETRATION'
    if all(label == 'FREE' for label in labels):
        return 'FREE'
    return 'UNKNOWN'


def twins(a, b):
    equal = a['target'] == b['target'] and a['estimate_sha256'] == b['estimate_sha256']
    gaps = [a['historical_gap'], b['historical_gap'], a['current_gap'], b['current_gap']]
    ok = bool(np.allclose(gaps, [.03125, -.03125, .03125, .03125], rtol=0., atol=1e-12))
    return dict(indices=[a['index'], b['index']], gaps=gaps, equal=equal, passed=equal and ok)


def summarize(rows):
    if len(rows) != 1224 or [r['index'] for r in rows] != list(range(1224)):
        raise ValueError('expected 1224 ordered scores')
    expected = {**{g: 34 for g in COMMANDS}, 'still': 1, 'blank': 1,
                **{g: 2 for g in BOUNDARY + NUISANCE + CHANGES + CONTROL[1:]}}
    pairs, clips, by_layout = [], [], {}
    for seed in SEEDS:
        local = [r for r in rows if r['seed'] == seed]
        if Counter(r['group'] for r in local) != expected or sum(r['fixed'] for r in local) != 95:
            raise ValueError('incorrect layout census')
        by_layout[seed] = compare([r for r in local if r['fixed']])
        for s in (-1, 1):
            side = [r for r in local if r['sign'] == s]
            for g in BOUNDARY + NUISANCE + CHANGES + CONTROL[1:]:
                if sum(r['group'] == g for r in side) != 1:
                    raise ValueError('incorrect directional census')
            for g in COMMANDS:
                clip = [r for r in side if r['group'] == g]
                clips.append(dict(seed=seed, group=g, sign=s,
                                  **{m: command_state(clip, m) for m in METHODS}))
            a, b = [next(r for r in side if r['group'] == g) for g in CONTROL[-2:]]
            pairs.append(dict(seed=seed, sign=s, **twins(a, b)))
    valid = [r for r in rows if r['fixed']]
    overall = compare(valid)
    main = overall['all']['main']
    gates = dict(no_excess=not main['over_limit'], no_error=not main['wrong_decisions'],
                 twins=len(pairs) == 24 and all(p['passed'] for p in pairs),
                 blank=sum(r['group'] == 'blank' and r['main']['estimate'] is None for r in rows) == 12)
    for g in COMMANDS:
        for s in (-1, 1):
            gates[f'{g}_{s}'] = sum(c['group'] == g and c['sign'] == s and c['main'] == 'FREE'
                                     for c in clips) >= 11
    by_group = {}
    for g in FIXED:
        group = [r for r in valid if r['group'] == g]
        by_group[g] = dict(pooled=compare(group), by_side={
            s: compare([r for r in group if r['sign'] == s]) for s in sorted({r['sign'] for r in group})})
        if g in COMMANDS:
            continue
        minimum = 12 if g == 'still' else 22
        gates[g + '_coverage'] = sum(r['main']['estimate'] is not None for r in group) >= minimum
        if g in ('free', 'penetration', 'penetration_yaw'):
            gates[g + '_decision'] = sum(r['main']['decision'] == r['truth'] for r in group) >= minimum
    drift = [r for r in rows if r['group'] == 'sliding_texture']
    return dict(total=len(rows), fixed=len(valid), layouts=len(SEEDS), limits_m_deg=[E, ANGLE_E],
                overall=overall, by_layout=by_layout, by_group=by_group, commands=clips,
                pairs=pairs, texture_shift=[dict(index=r['index'], pose=r['pose'],
                                                apparent=r['main']['estimate']) for r in drift],
                gates=gates, passed=all(gates.values()))


if __name__ == '__main__':
    import sys
    scored = [json.loads(line) for line in Path(sys.argv[1]).read_bytes().splitlines()]
    print(json.dumps(summarize(scored), allow_nan=False))
