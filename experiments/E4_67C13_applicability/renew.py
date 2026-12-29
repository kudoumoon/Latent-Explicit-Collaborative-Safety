"""C13-C. Offline paired static, forward and reversed velocity sweeps at 199 mm."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C11_value import v3_adapter as v3
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.pair_run import B4
from experiments.E4_67C11_value.paired_check import _calibration, _xyz
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import CAL, KEYS, PINS, _canonical, _npz, admission
from wms.safemove import require
from wms.spatial import Body, EPS
from . import clock, content, motion

CLOCK = 'a2eb4a7575a3cb5806f241ca431ef87b267d5dd73c03d08070acaeee1e67d4be'
POINTS = ('uv', 'xyz', 'in_scope', 'velocity', 'known', 'support', 'ambiguous', 'fit', 'static_fit')
STRATA = dict(shared_terminal=86, old_only=8, neither=84, one=2)
SETS = ('raw', 'common_retained', 'shared')
SUPPORT = ('both_known', 'both_unique')


def verify_points(geo, p):
    k, pose, _ = _calibration(*(geo[key] for key in CAL))
    require(geo['depth_m'].shape == (49, 360, 624)
            and np.max(abs(pose[:, 1, 3])) <= v3.HEIGHT_TOL, 'C13-C calibration')
    row, col = np.divmod(np.arange(4800), 80)
    u, v = 35 + 7*col, 3 + 6*row
    d = geo['depth_m'][48, v, u].astype(float)
    xyz = _xyz(k, pose, 48, v, u, d)
    valid = (d > .05) & (d < 100.)
    inside = valid & (abs(xyz[:, 1]) <= .50)
    require(np.array_equal(p['uv'], np.column_stack((u, v)))
            and np.array_equal(xyz, p['xyz']) and np.array_equal(inside, p['in_scope']),
            'C13-C native pixel or depth')
    require(all(x.shape == (4800,) and x.dtype == bool for x in
                (p['known'], p['ambiguous'], p['in_scope']))
            and all(x.shape == (4800,) for x in (p['support'], p['fit'], p['static_fit']))
            and p['support'].dtype.kind in 'iu' and np.isin(p['support'], np.arange(5)).all()
            and np.array_equal(p['known'], p['support'] >= 2)
            and p['velocity'].shape == xyz.shape and not p['velocity'][:, 1].any()
            and np.isin(p['velocity'], motion.GRID[:, 0]).all()
            and ((0 <= p['static_fit']) & (p['static_fit'] <= p['fit']) & (p['fit'] <= 1)).all()
            and all(not p[key][~inside].any() for key in POINTS[3:]), 'C13-C estimate')
    return d, valid


def retained(geo, p, edges):
    """Rebuild retention including measured, statically non-intersecting points."""
    # Same registered up as C11 intake.calibrate(counterfactual). Only the
    # endpoints are needed for CLOCK's exact straight-line interval calculation.
    a = geo['actions_m']
    plan = np.tile(np.eye(4), (34, 2, 1, 1))
    plan[:, 1, :3, 3] = a
    poses, paths = v3.horizontal(dict(geo, request_cv=plan), [0., -1., 0.])
    paths[:, :, 2] = 1.
    k, sub = v3.reduced(geo['K_rgb'], geo['depth_m'])
    state = v3._write(poses, geo['t_s'], k, sub, 0, {})
    s = state.surface
    t, pix, points = s['t'], s['pixel'], s['p']
    now = t == 48
    ids = pix[now]
    mask = np.zeros(4800, bool)
    mask[ids] = True
    axes = v3.basis_cv(geo['camera_cv'].astype(float), [0., -1., 0.])
    require(state.tick == 48 and mask.sum() == len(ids)
            and np.allclose(points[now]-paths[0, 0], p['xyz'][ids] @ axes.T,
                            atol=1e-10, rtol=0), 'C13-C retained pixel identity')
    depth = sub[t, pix//80, pix % 80]
    hits = np.zeros((34, 4800), bool)
    old = np.zeros(34, int)
    for j, (start, end) in enumerate(paths):
        hit, lo, hi, left, right = clock.intervals(points, start, end)
        obs = edges[edges[:, 1] == j]
        keys = np.column_stack((t, pix, depth))[hit]
        require(np.array_equal(obs[:, 2:5], keys)
                and np.allclose(obs[:, 5:7], np.column_stack((lo, hi))[hit], atol=1e-10, rtol=0)
                and np.array_equal(obs[:, 7:9], np.column_stack((left, right))[hit])
                and np.array_equal(obs[:, 11], geo['t_s'][-1]-geo['t_s'][t[hit]]),
                f'C13-C static intervals {j}')
        hits[j, pix[now & hit]] = True
        old[j] = (hit & ~now).sum()
    return mask, hits, old


def sweep(p, action):
    """Keep t=0, STOP, caps and all measured points. Unsupported CV is masked."""
    xyz, v = p['xyz'], p['velocity']
    zero = np.zeros_like(v)

    def hit(velocity):
        return motion.distances(xyz, velocity, action)[0] < Body.radius-EPS

    static = hit(zero) & p['in_scope']
    cv = hit(v) & p['known']
    reverse = hit(-v) & p['known']
    start = motion.distances(xyz, zero, np.zeros(3))[0] < Body.radius-EPS
    start &= p['in_scope']
    require(not (start & ~static).any()
            and not (start & p['known'] & ~(cv & reverse)).any(), 'C13-C lost initial hit')
    return static, cv, reverse, start


def collect(jobs, bank, records, edges, rows):
    hits = {key: np.zeros((*rows.shape, 4800), bool) for key in ('static', 'cv', 'reverse')}
    histories = []
    for h, job in enumerate(jobs):
        key = f'{231+h:03d}'
        require(job.key == key, 'C13-C canonical history')
        name = key+'.npz'
        geo = _npz(job.prep/'geo'/name, job.geo, (*CAL, 'depth_m', 'actions_m'))
        feature_sha, point_sha = records[key]
        features = _npz(bank/name, feature_sha, (*content.BLOCKS, *motion.BLOCKS, 'actions'))
        _canonical(geo['actions_m'])
        require(np.array_equal(features['actions'], geo['actions_m']), 'C13-C actions')
        p = _npz(bank/'points'/name, point_sha, POINTS)
        d, valid = verify_points(geo, p)
        keep, expected, old = retained(geo, p, edges[edges[:, 0] == h])
        for j, action in enumerate(geo['actions_m']):
            static, cv, reverse, start = sweep(p, action)
            require(np.array_equal(keep & static, expected[j]), f'C13-C sweep {key} {j}')
            take = rows == 34*h+j
            if take.any():
                hits['static'][take], hits['cv'][take], hits['reverse'][take] = static, cv, reverse
        histories.append(dict(depth=d, valid=valid, scope=p['in_scope'], retained=keep,
                              start=start, old=old, actions=geo['actions_m'],
                              **{k: geo[k] for k in CAL},
                              **{k: p[k] for k in ('velocity', 'known', 'support', 'ambiguous')}))
        if h % 10 == 9:
            print(h+1, flush=True)
    data = {k: np.stack([x[k] for x in histories]) for k in histories[0]}
    h, j = np.divmod(rows, 34)
    for k in (*CAL, 'actions', 'depth', 'scope', 'start'):
        require(np.array_equal(data[k][h[:, 0]], data[k][h[:, 1]]), 'C13-C paired '+k)
    require(np.array_equal(hits['static'][:, 0], hits['static'][:, 1]), 'C13-C paired static')
    return dict(rows=rows, **data, **hits, old_count=data['old'][h, j])


def categories(old, terminal, shared):
    total = old + terminal
    both = (total > 0).all(1)
    require(np.array_equal(both & (terminal > 0).any(1), shared), 'C13-C double reject')
    return np.select([shared, both, (total == 0).all(1)],
                     ['shared_terminal', 'old_only', 'neither'], default='one')


def compare(data):
    h = data['rows']//34
    known = data['known'][h]
    unique = known & ~data['ambiguous'][h]
    keep = data['retained'][h]
    terminal = data['static'] & keep
    shared = terminal.all(1)
    data.update(shared=shared, both_known=known.all(1), both_unique=unique.all(1),
                common_unique=shared & unique.all(1), terminal_count=terminal.sum(2))
    data['stratum'] = categories(data['old_count'], data['terminal_count'], shared.any(1))
    sets = dict(raw=data['scope'][h[:, 0]], common_retained=keep.all(1) & data['scope'][h[:, 0]],
                shared=shared)
    for key, output in [('cv', 'gap'), ('reverse', 'reverse_gap')]:
        delta = data[key][:, 0].astype(int)-data[key][:, 1]
        data[output] = np.stack([np.column_stack([
            (delta * sets[s] * data[k]).sum(1) for k in SUPPORT]) for s in SETS], axis=1)
    return sets


def four(x):
    """Counts on the first dimension. Each side occupies one bit."""
    return np.bincount(2*x[:, 0]+x[:, 1], minlength=4).tolist()


def same_points(data, use, sel):
    # Denominator is pair-pixel occurrences, not unique objects or histories.
    use = use & sel[:, None]
    result = dict(points=int(use.sum()), pairs=int(use.any(1).sum()),
                  unsupported=int((use & ~data['both_known']).sum()),
                  tied=int((use & data['both_known'] & ~data['both_unique']).sum()),
                  unique=int((use & data['both_unique']).sum()))
    for name in SUPPORT:
        mask = use & data[name]
        table = dict(comparable_pairs=int(mask.any(1).sum()))
        for key in ('static', 'cv', 'reverse'):
            selected = data[key] & mask[:, None]
            counts = selected.sum(2)
            diff = counts[sel, 0]-counts[sel, 1]
            table[key] = dict(points=four(data[key].transpose(0, 2, 1)[mask]),
                              pairs=four((counts > 0)[mask.any(1)]),
                              gap=[int((diff < 0).sum()), int((diff == 0).sum()),
                                   int((diff > 0).sum())])
        result[name] = table
    return result


def summary(data, sets):
    h = data['rows']//34
    keep, known, tied = (data[k][h] for k in ('retained', 'known', 'ambiguous'))
    static, cv = data['static'], data['cv']
    other = data['old_count'] > 0
    result = {}
    for key in ('all', *STRATA):
        sel = np.ones(len(h), bool) if key == 'all' else data['stratum'] == key
        stats = dict(n=int(sel.sum()), old=four(other[sel]),
                     v3=four((other | (data['terminal_count'] > 0))[sel]),
                     starts=four(data['start'][h][sel].any(2)))
        for name, mask in [('raw', data['scope'][h]), ('retained', keep)]:
            s, m = static & mask, cv & mask
            entry = (m & ~s).any(2)
            stats[name] = dict(static=four(s[sel].any(2)), cv=four(m[sel].any(2)),
                               enter=four(entry[sel]), enter_without_static=four(
                                   (entry & ~static.any(2))[sel]),
                               insufficient_static=four((s & ~known)[sel].any(2)),
                               tied_static=four((s & known & tied)[sel].any(2)),
                               unique_static=four((s & known & ~tied)[sel].any(2)))
        # Untouched older and non-shared static witnesses can still coexist.
        stats['other_sources'] = four((other | (static & keep & ~data['shared'][:, None]).any(2))[sel])
        stats['outside_common_unique'] = four(
            (other | (static & keep & ~data['common_unique'][:, None]).any(2))[sel])
        stats['same'] = {k: same_points(data, mask, sel) for k, mask in sets.items()}
        result[key] = stats
    return dict(grid=dict(samples=int(data['scope'].size), valid=int(data['valid'].sum()),
                          scope=int(data['scope'].sum()), retained=int((data['retained'] & data['scope']).sum()),
                          known=int(data['known'].sum()), tied=int((data['known'] & data['ambiguous']).sum())),
                order=['neither', 'FREE_only', 'BLOCK_only', 'both'], gap_order=['-', '0', '+'],
                sets=SETS, support=SUPPORT, strata=result)


def main(out, prep, pilot, full, clock_dir, bank, bank_sha):
    mapping, jobs = admission(prep, pilot, full)
    meta, b = check(clock_dir, CLOCK), check(bank, bank_sha)
    require(meta['parents'][0] == PINS['prep1'] and b['pins'] == PINS and b['writer'] == B4
            and sorted(b['records']) == list(KEYS) and all(mapping[k]['split'] == 'dev'
            and sorted(mapping[k]['order']) == list(range(34)) for k in KEYS[231:]),
            'C13-C parents')
    edges = _npz(clock_dir/'intervals.npz', meta['edges'], ('edges', 'contacts'))['edges']
    pairs = _npz(clock_dir/'pairs.npz', meta['pairs'], ('rows', 'common', 'names'))
    rows = pairs['rows']
    require(rows.shape == (180, 2) and np.unique(rows, axis=0).shape == rows.shape
            and (rows >= 0).all() and (rows < 3060).all()
            and (rows[:, 0] % 34 == rows[:, 1] % 34).all()
            and (pairs['names'].ravel()[rows] == ['BLOCK', 'FREE']).all()
            and Body.radius-EPS == .199 and Body.half == .30, 'C13-C panel')
    data = collect(jobs[231:], bank, b['records'], edges, rows)
    sets = compare(data)
    require(Counter(data['stratum']) == STRATA
            and np.array_equal(data['terminal_count']+data['old_count'], pairs['common'][:, :2])
            and np.array_equal(data['shared'].sum(1), pairs['common'][:, 3]), 'C13-C strata')
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **data)
    dump(out/'done.json', dict(clock=CLOCK, pins=PINS, bank=bank_sha,
                               summary=dump(out/'summary.json', summary(data, sets)),
                               private=digest(out/'private.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:7]), sys.argv[7])
