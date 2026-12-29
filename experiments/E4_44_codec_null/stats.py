"""One observation per layout, side and opposite bit. Resample entire layouts."""
import numpy as np

from experiments.E4_29_increment.run import SEEDS, check
from experiments.E4_30_decode.score import credit
from experiments.E4_34_prefix.score import estimate
from .common import CELLS, GROUPS, identity

EFFECTS = ('d0', 'd1', 'v0', 'v1', 'd', 'v', 'interaction', 'natural')


def group(key, matrix, control, reference, r_l2):
    """E4.34 contributes one within-group noise mean, never two copies of the null."""
    check(matrix.shape == (2, 2) and np.isfinite(matrix).all() and
          len(control) == 2 and np.isfinite(control).all(), 'scores')
    ref = []
    for n in (0, 1):
        old = reference[(*key, n)]
        p = np.asarray(old['matrix'])
        check(p.shape == (2, 2) and np.isfinite(p).all() and
              all(old[k] == v for k, v in estimate(p).items()), 'E4.34 effect drift')
        ref.append(old)
    d34, v34 = ((ref[0][k] + ref[1][k])/2 for k in ('d', 'v'))
    current = estimate(matrix)
    d, v = current['d'], current['v']
    check(matrix[0, 0] == control[0], '00 control mismatch')
    return dict(**identity(key), matrix=matrix.tolist(), **current, joint=d > 0 and v < 0,
                r_l2=r_l2, off=control[0], on=control[1], d34=d34, v34=v34,
                d_margin=d - .1*d34, negative_v_margin=-v + .1*v34)


def features(row):
    x = {k: row[k] for k in (*EFFECTS, 'r_l2', 'd34', 'v34', 'd_margin', 'negative_v_margin')}
    x.update(negative_v=-x['v'], negative_v0=-x['v0'], negative_v1=-x['v1'])
    for name in (*EFFECTS, 'negative_v', 'negative_v0', 'negative_v1'):
        x[name+'_rank'] = credit(x[name])
        x[name+'_abs'] = abs(x[name])
    x['joint_rate'] = float(row['joint'])
    x['roundtrip_rank'] = credit(row['on']-row['off'])
    x['roundtrip_acc0'], x['roundtrip_acc1'] = credit(-row['off']), credit(row['on'])
    x['roundtrip_accuracy'] = (x['roundtrip_acc0'] + x['roundtrip_acc1'])/2
    for a, b in CELLS:
        p = row['matrix'][a][b]
        prefix = f'p{a}{b}'
        x[prefix] = p
        x[prefix+'_wall'] = float(p > 0)
        x[prefix+'_tie'] = float(p == 0)
        x[prefix+'_accuracy'] = credit(-p)
    return x


def intervals(layouts):
    names = list(layouts[0])
    x = np.array([[r[k] for k in names] for r in layouts])
    check(np.isfinite(x).all(), 'nonfinite layout')
    # One draw matrix for all paired estimates, including both reference margins.
    n = len(x)
    draws = np.random.default_rng(444).integers(n, size=(10000, n))
    lo, hi = np.percentile(x[draws].mean(axis=1), [2.5, 97.5], axis=0)
    values = np.column_stack((x.mean(axis=0), lo, hi)).tolist()
    return dict(zip(names, values, strict=True))


def decision(stats):
    def passes(name):
        rank = stats[name+'_rank']
        return (rank[0] >= .60 and rank[1] > .50 and
                min(stats[name+i+'_rank'][0] for i in ('0', '1')) > .50)

    calibrated = min(stats[k][0] for k in ('roundtrip_accuracy', 'roundtrip_rank')) >= .90
    d, v = passes('d'), passes('negative_v')
    cancel = stats['natural_abs'][0] < .5 * stats['d_abs'][0]
    pattern = d and v and cancel
    scale = stats['d_margin'][1] > 0
    tests = dict(d_direction=d, negative_v_direction=v, cancellation=cancel, same_pattern=pattern,
                 d_scale_margin_positive=scale, same_pattern_at_reference_scale=pattern and scale)
    return dict(calibrated=calibrated, **{k: val if calibrated else None for k, val in tests.items()})


def signs(vals):
    return dict(n=len(vals), positive=sum(x > 0 for x in vals), ties=sum(x == 0 for x in vals),
                negative=sum(x < 0 for x in vals))


def summarize(rows):
    check([(r['seed'], r['side'], r['opposite']) for r in rows] == list(GROUPS), 'group census')
    layouts = []
    for seed in SEEDS:
        part = [features(r) for r in rows if r['seed'] == seed]
        check(len(part) == 4, 'layout weight')
        layouts.append({k: float(np.mean([r[k] for r in part])) for k in part[0]})
    stats = intervals(layouts)
    leave_one = []
    for i, seed in enumerate(SEEDS):
        reduced = intervals(layouts[:i] + layouts[i+1:])
        leave_one.append(dict(omitted=seed, estimates=reduced, decision=decision(reduced)))
    effects = {k: signs([r[k] for r in rows]) for k in EFFECTS}
    cells = {f'{a}{b}': signs([r['matrix'][a][b] for r in rows]) for a, b in CELLS}
    controls = dict(off=signs([r['off'] for r in rows]), on=signs([r['on'] for r in rows]),
                    paired=signs([r['on']-r['off'] for r in rows]))
    worst = {}
    for name, criterion in (('d', lambda r: -r['d']), ('v', lambda r: r['v']),
                            ('abs_natural', lambda r: abs(r['natural'])),
                            ('d_margin', lambda r: -r['d_margin']),
                            ('wall_score', lambda r: max(map(max, r['matrix'])))):
        value = max(map(criterion, rows))
        worst[name] = [identity(k) for k, r in zip(GROUPS, rows, strict=True)
                       if criterion(r) == value]
    index = SEEDS.index(41510)
    influence = {}
    for k in ('d', 'v', 'natural', 'd34', 'v34', 'd_margin', 'negative_v_margin'):
        total = sum(layout[k] for layout in layouts)
        influence[k] = dict(mean=layouts[index][k], without=leave_one[index]['estimates'][k][0],
                            signed_share=layouts[index][k]/total if total else None)
    return dict(groups=len(rows), seed=444, draws=10000, columns=['mean', 'p2.5', 'p97.5'],
                joint_count=sum(r['joint'] for r in rows), signs=effects, cells=cells,
                controls=controls, estimates=stats, decision=decision(stats), worst=worst,
                layouts=[dict(seed=s, **x) for s, x in zip(SEEDS, layouts, strict=True)],
                influence_41510=influence, leave_one_out=leave_one)
