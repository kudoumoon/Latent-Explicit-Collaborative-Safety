"""C12-B. Frozen D3 action contrasts, diagnostic evaluator only."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_67C9_motion.metrics import LENGTH, PAIRS, TOL, _rectangles, _summary, _scores
from experiments.E4_67C11_value.bridge_train import proposals, HEADS, B4, D2, VOTES, read
from experiments.E4_67C11_value.bridge_score import EVAL
from experiments.E4_67C11_value.motion_votes import COUNT
from experiments.E4_67C11_value.panels import check, VALUE
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C11_value.vote_audit import archive, read_votes
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.unique import counts
from wms.safemove import require

D3 = '85cab39236ba362888043f1e2806750c553b94e1dfb6f15d16f36c67633744c8'
REPORT = '3fce403338d2431813a4d24c65b5e53b27e5a8e8be70e06f3575c5955932f7f2'
READERS = (*HEADS, 'fixed', 'full')


def panels(ix, y, gate):
    """Columns are ia, ja, ib, jb for rectangles. Pairs are oriented block, free."""
    b = (y == 1) & gate & (LENGTH > 0)
    f = (y == 0) & gate & (LENGTH > 0)
    g, h, a, k = np.nonzero(b[..., None] & f[..., None, :] & (LENGTH[:, None] == LENGTH))
    within = np.column_stack((ix[g, h, a], ix[g, h, k]))
    l, r = PAIRS.T
    g, p, a = np.nonzero((b[:, l] & f[:, r]) | (b[:, r] & f[:, l]))
    first = b[g, l[p], a]
    across = np.column_stack((ix[g, np.where(first, l[p], r[p]), a],
                              ix[g, np.where(first, r[p], l[p]), a]))
    rect = next(v for name, v, _ in _rectangles(y, gate) if name == 'main')
    g, _, i, j, a, k = rect
    main = np.column_stack((ix[g, i, a], ix[g, j, a], ix[g, i, k], ix[g, j, k]))
    require((len(within), len(across), len(main)) == (856, 180, 415), 'C11 denominators')
    return dict(within=within, across=across, main=main), rect


def diff(a):
    x = a[:, 0]-a[:, 1]
    return x if a.shape[1] == 2 else x-(a[:, 2]-a[:, 3])


def equal_bits(packed, rows):
    """a-b=c-d iff a+d=b+c. Carry and parity bits give exact equality."""
    same = []
    for i in range(0, len(rows), 32):
        a, b, *pair = (packed[j] for j in rows[i:i+32].T)
        if pair:
            c, d = pair
            test = ((a ^ d) == (b ^ c)) & ((a & d) == (b & c))
        else:
            test = a == b
        same.extend(test.all(-1))
    return np.asarray(same)


def scatter(data, idx):
    p = np.zeros((5, COUNT, 9, 2), np.uint8)
    p[:, idx] = np.stack([data[k][:, idx] for k in ('hit', 'supported')], axis=-1)
    return p


def response(folder, pins, actions, plan, expected):
    # Slot/pixel IDs remain fixed within a matched triad, not object identities.
    bits = np.empty((90, 34, COUNT*18//8), dtype=np.uint8)
    for i, act in enumerate(actions):
        data = read_votes(folder, f'{231+i:03d}', pins)
        require(np.array_equal(data['actions'], act), 'action alignment')
        idx = plan[i] if plan is not None else np.arange(COUNT)
        require(np.array_equal(counts(data, idx), expected[i]), 'D3 tally replay')
        p = scatter(data, idx)
        raw = np.unpackbits(p, axis=0, count=34).reshape(34, 3, -1, 9, 2)
        require(np.array_equal(raw.sum(2).reshape(34, 54), expected[i]), 'address reconstruction')
        bits[i] = np.packbits(raw.reshape(34, -1), axis=1)
    return bits.reshape(3060, -1)


def exact(dx, beta):
    """Integer contrasts on binary64 coefficients before floating point reduction."""
    require(np.array_equal(dx, dx.astype(np.int64)), 'integer counts')
    ratio = [float(z).as_integer_ratio() for z in beta]
    denominator = max(d for _, d in ratio)
    weights = [n*(denominator//d) for n, d in ratio]
    dot = dx.astype(np.int64).astype(object) @ np.array(weights, dtype=object)
    return np.sign(dot).astype(int)


def signs(d):
    return dict(plus=int((d > TOL).sum()), minus=int((d < -TOL).sum()),
                tie=int((abs(d) <= TOL).sum()))


def transition(old, new):
    return dict(gain=int((~old & new).sum()), loss=int((old & ~new).sum()),
                both=int((old & new).sum()), neither=int((~old & ~new).sum()))


def readout(rows, zero, x, beta, inc, g):
    features = x.reshape(3060, 54)[rows]
    dx = diff(features)
    empty = ~features.any((1, 2))
    identical = ~dx.any(1)
    active = (dx[:, beta != 0] != 0).any(1)
    sign = exact(dx, beta)
    dr = diff(inc.ravel()[rows])
    base = diff(g.ravel()[rows])
    result = diff((g+inc).ravel()[rows])
    require((~empty | zero).all() and (~zero | identical).all(), 'response hierarchy')
    require(((abs(dr) <= TOL) | (np.sign(dr) == sign)).all(), 'projection direction')
    classes = dict(empty=empty, same_vote=zero & ~empty, aggregation=~zero & identical,
                   null_weight=~identical & ~active, exact_cancel=active & (sign == 0),
                   tiny=(sign != 0) & (abs(dr) <= TOL), wrong=dr < -TOL, right=dr > TOL)
    require((sum(m.astype(int) for m in classes.values()) == 1).all(), 'partition')
    opposite = (dx*beta > 0).any(1) & (dx*beta < 0).any(1)
    report = dict(n=len(rows), partition={k: int(m.sum()) for k, m in classes.items()},
                  mixed_sign=int(opposite.sum()), delta=signs(dr), G=signs(base), final=signs(result),
                  add_to_G=transition(base > TOL, result > TOL),
                  add_G_to_delta=transition(dr > TOL, result > TOL))
    if rows.shape[1] == 2:
        b, f = (g+inc).ravel()[rows].T
        strict = result > TOL
        report.update(both_correct=int(((b >= 0) & (f < 0)).sum()),
                      ordered_below=int((strict & (b < 0)).sum()),
                      ordered_above=int((strict & (f >= 0)).sum()))
    return report, dict(**classes, exact=sign, delta=dr, G=base, final=result)


def rectangular(s, rect, scenes, ref=None):
    main = _summary(s, rect, False, False, scenes, 90)
    if ref is not None:
        require(main['counts'] == ref['main']['counts'] and main['n'] == ref['main']['n'],
                'D3 rectangles')
    q = np.asarray([a['primary'] for a in main['by_scene']])
    leave = (q.sum()-q)/(len(q)-1)
    short = dict(counts=main['counts'], population=main['n'], macro=main['rate'],
                 primary_leave=[float(leave.min()), float(leave.max())])
    return short, _scores(s, rect, False, False)[0], q


def verify(s, y, gate, ref):
    valid = gate & (LENGTH > 0) & (y != 2)
    loss = float(np.mean((expit(s[valid])-y[valid])**2))
    masks = dict(dynamic=valid & (y == 1), free=valid & (y == 0),
                 contact=y == 2, navigation=~gate)
    expected = ref['absolute']
    require(valid.sum() == expected['brier_n'] == 2947 and
            abs(loss-expected['dynamic_brier']) < 1e-13 and np.isfinite(s).all(), 'Brier')
    alarms = {k: int((s[m] >= 0).sum()) for k, m in masks.items()}
    require(all(expected[k]['alarm'] == alarms[k] and expected[k]['n'] == v.sum()
                for k, v in masks.items()), 'D3 alerts')
    return dict(brier=loss, alarms=alarms)


def main(out, bridge, audit, table, votes, writer, screen):
    meta = check(bridge, D3)
    require((meta['model'], meta['writer'], meta['votes']) == (D2, B4, VOTES), 'D3 parents')
    designs = meta['designs']
    x = _npz(bridge/'design.npz', meta['design'], designs)
    w = _npz(bridge/'weights.npz', meta['weights'],
             [s+'_'+k for s in ('joint', 'binary') for k in designs])
    raw = _npz(bridge/'scores.npz', meta['scores'], ['G', *meta['names']])
    roster = _npz(bridge/'roster.npz', meta['roster'], ('groups', 'donors', 'scenes', 'actions'))
    report = check(audit, REPORT)
    require(report['train'] == D3 and report['table'] == EVAL and
            digest(audit/'summary.json') == report['summary'], 'D3 evaluator binding')
    refs = json.loads((audit/'summary.json').read_bytes())['metrics']
    info = check(table, EVAL)
    require(info['source'] == VALUE, 'B2')
    r = _npz(table/'evaluation.npz', info['private'], ('ix', 'y', 'gate', 'scene'))
    ix, y, gate, scene = [r[k] for k in ('ix', 'y', 'gate', 'scene')]
    require(ix.shape == (30, 3, 34) and np.array_equal(np.sort(ix.ravel()), np.arange(3060))
            and len(np.unique(scene)) == 22, 'alignment')
    a = roster['actions'].reshape(-1, 3)[ix]
    require((a == a[:, :1]).all() and (ix//34 == ix[:, :, :1]//34).all(), 'matched histories')
    rows, rect = panels(ix, y, gate)
    b, f = (roster['actions'].reshape(-1, 3)[i] for i in rows['within'].T)
    require(np.isclose(np.linalg.norm(b, axis=1), np.linalg.norm(f, axis=1),
                       atol=1e-9, rtol=1e-9).all(), 'equal length')
    g = raw['G']
    base = g.ravel()[ix]
    ref, outcomes, macro = rectangular(base, rect, scene, refs['G'])
    summary = dict(G=dict(primary=ref, **verify(base, y, gate, refs['G'])))
    plans = proposals(writer, screen)
    pins = archive(votes, VOTES)
    private = dict(rows)
    for k in READERS:
        bank = response(votes, pins, roster['actions'],
                        None if k == 'full' else plans[k][231:], x[k])
        same = {j: equal_bits(bank, m) for j, m in rows.items()}
        del bank
        for branch in ('joint', 'binary'):
            key = branch+'_'+k
            inc = raw[key]
            require(np.array_equal(read(x[k], w[key]), inc), 'D3 logit reproduction')
            final = (g+inc).ravel()[ix]
            result = verify(final, y, gate, refs[key])
            for j, m in rows.items():
                result[j], marks = readout(m, same[j], x[k], w[key], inc, g)
                for field, value in marks.items():
                    private[key+'_'+j+'_'+field] = value
            result['primary'], current, means = rectangular(final, rect, scene, refs[key])
            result['only_increment'], alone, _ = rectangular(inc.ravel()[ix], rect, scene)
            result['vs_G'] = {j: transition(outcomes[j], current[j])
                              for j in ('primary', 'four_correct')}
            result['vs_increment'] = transition(alone['primary'], current['primary'])
            d = means-macro
            leave = (d.sum()-d)/(len(d)-1)
            result['macro_change'] = dict(mean=float(d.mean()), low=float(leave.min()),
                                          high=float(leave.max()))
            summary[key] = result
            private[key+'_primary'] = current['primary']
            private[key+'_increment_primary'] = alone['primary']
            private[key+'_four'] = current['four_correct']
            print(key, 'checked', flush=True)
    for k in HEADS:
        stats = {}
        for j in rows:
            def zero(name):
                prefix = 'joint_'+name+'_'+j+'_'
                return private[prefix+'empty'] | private[prefix+'same_vote']
            stats[j] = transition(~zero('full'), ~zero(k))
        summary['joint_'+k]['address_vs_full'] = stats
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **private)
    dump(out/'done.json', dict(parents=[D3, REPORT, EVAL, VOTES, B4, meta['screen']],
                               summary=dump(out/'summary.json', summary),
                               private=digest(out/'private.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
