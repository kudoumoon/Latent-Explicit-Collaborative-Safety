"""C13-A. Static witness exposure in future candidate time, diagnostic only."""
import json
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from wms.spatial import Body, EPS, distances
from experiments.E4_67C11_value import v3_adapter as v3
from experiments.E4_67C11_value.intake import load, dump, digest
from experiments.E4_67C11_value.panels import registration, evaluation, check, A1
from experiments.E4_67C11_value.replay import receipt
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C11_value.source_check import support
from experiments.E4_67C12_diagnosis.contrast import EVAL, panels


def intervals(points, start, end):
    """Exact segment model with horizontal displacement. Open roots clipped to [0,1]."""
    require(start[2] == end[2], 'horizontal')
    d, a = points-start, (end-start)[:2]
    height = np.maximum(abs(d[:, 2])-Body.half, 0.)
    v2 = a @ a
    b = d[:, :2] @ a / v2 if v2 else np.zeros(len(d))
    rho = (Body.radius-EPS)**2-height**2
    delta = rho-((d[:, :2]-b[:, None]*a)**2).sum(1)
    width = np.sqrt(np.maximum(delta, 0.)/v2) if v2 else np.ones(len(d))*2
    lo, hi = np.maximum(0., b-width), np.minimum(1., b+width)
    inside = (delta > 0.) & (hi > lo)
    left = ((d[:, :2]**2).sum(1) < rho) & inside
    right = (((d[:, :2]-a)**2).sum(1) < rho) & inside
    return inside, lo, hi, left, right


def extract(x, up, saved, permutation, sample):
    v3._check(x, 'counterfactual', True)
    poses, paths = v3.horizontal(x, up)
    k, sub = v3.reduced(x['K_rgb'], x['depth_m'])
    state = v3._write(poses, x['t_s'], k, sub, 0, {})
    require(state.digest() == saved['v3_log']['state'] and state.tick == 48, 'state')
    paths[:, :, 2] = 1.
    orig, top = support(state, paths, saved['v3'])
    paths, hit = paths[permutation], orig[permutation]
    s = state.surface
    t, pixel, points = s['t'], s['pixel'], s['p']
    used = (t < 48) & hit.any(0)
    require(np.array_equal(hit[:, used], sample['hit'])
            and np.array_equal(pixel[used], sample['pixel'])
            and np.array_equal(t[used], sample['tick'])
            and np.array_equal(hit[:, t == 48].any(1), sample['current'])
            and np.array_equal(x['actions_m'][permutation], sample['actions']), 'E0')
    stop, = np.flatnonzero(~sample['actions'].any(1))
    depth = sub[t, pixel//80, pixel % 80]
    values, bank, contacts = [], [], []
    for j, path in enumerate(paths):
        mask, lo, hi, left, right = intervals(points, path[0], path[-1])
        require(np.array_equal(mask, hit[j]) and np.array_equal(left, hit[stop]), 'strict sweep')
        gap = distances(points, path, Body.half)-Body.radius
        contacts.append(int((abs(gap) <= EPS).sum()))
        keys = {}
        for i in np.flatnonzero(mask):
            key = (int(t[i]), int(pixel[i]), float(depth[i]))
            require(key not in keys, 'duplicate witness')
            keys[key] = (lo[i], hi[i])
            values.append((j, *key, lo[i], hi[i], left[i], right[i], gap[i],
                           top[permutation[j], i], x['t_s'][-1]-x['t_s'][t[i]]))
        bank.append(keys)
    return bank, values, contacts


def stats(a):
    return np.quantile(a, [0., .25, .5, .75, 1.]).tolist() if len(a) else []


def analyse(names, bank, contacts, rows, views, scenes):
    n = np.array([len(v) for v in bank])
    late = np.array([sum(k[0] == 48 for k in v) for v in bank])
    first = np.array([min((a[0] for a in v.values()), default=np.inf) for v in bank])
    table, common, same = {}, [], []
    for key in np.unique(names):
        sel = names.ravel() == key
        c = np.asarray(contacts)[sel]
        table[key] = dict(n=int(sel.sum()), edges=int(n[sel].sum()), old=int((n[sel]-late[sel]).sum()),
                          terminal=int(late[sel].sum()), no_hit=int((n[sel] == 0).sum()),
                          only_old=int(((late[sel] == 0) & (n[sel] > 0)).sum()),
                          only_current=int(((n[sel] == late[sel]) & (late[sel] > 0)).sum()),
                          at_start=int((first[sel] == 0).sum()), band=int((c > 0).sum()),
                          first=stats(first[sel & (n > 0)]))
    for i, j in rows:
        a, b = bank[i], bank[j]
        shared = a.keys() & b.keys()
        current = [k for k in shared if k[0] == 48]
        require(all(np.allclose(a[k], b[k], atol=1e-6, rtol=0) for k in current), 'clock')
        common.append((len(a), len(b), len(shared), len(current),
                       min((a[k][0] for k in current), default=-1),
                       max((a[k][1] for k in current), default=-1)))
    # Matched direction and subsegment. Longer action reaches each common distance earlier.
    for h, (_, _, sample) in enumerate(views):
        a = sample['actions'].astype(float)
        length = np.linalg.norm(a, axis=1)
        for i, j in zip(*np.where((length[:, None] > 0) & (length[:, None]+1e-5 < length))):
            if np.linalg.norm(a[i]/length[i]-a[j]/length[j]) > 1e-6:
                continue
            shorter, longer = bank[34*h+i], bank[34*h+j]
            r = length[i]/length[j]
            require(shorter.keys() <= longer.keys() and all(
                abs(shorter[k][0]*r-longer[k][0]) < 1e-5 for k in shorter), 'common path')
            same.append((names[h, i], names[h, j], len(shorter), len(longer)-len(shorter)))
    c = np.array(common)
    have = c[:, 3] > 0
    require(have.sum() == 86 and (c[:, :2] > 0).all(1).sum() == 94, 'F reproduction')
    alternatives = {}
    for u, v, short, extra in same:
        x = alternatives.setdefault(f'{u}->{v}', [0, 0, 0])
        x[0] += 1
        x[1] += int(short > 0)
        x[2] += int(short > 0 and not extra)
    return c, dict(strata=table, collinear=alternatives, paired=dict(
        common_terminal=int(have.sum()), first=stats(c[have, 4]), last=stats(c[have, 5]),
        scenes=len(np.unique(scenes[rows[have, 0]//34])), first_after_half=int((c[:, 4] > .5).sum()),
        neither=int((c[:, :2] == 0).all(1).sum()), examples=c[[9, 103]].tolist()))


def main(out, prep, base, geo, source, audit, table):
    check(geo, A1)
    records, index = receipt(base), receipt(geo)
    views, g, scene = registration(prep, base, source)
    bank, edges, contacts = [], [], []
    for h, (ref, permutation, v) in enumerate(views):
        i = ref['index']
        row, meta = records[i], index[i]
        require(digest(geo/meta['name']) == meta['sha'] and meta['input_sha'] == row['sha'], 'A1')
        saved = json.loads((geo/meta['name']).read_bytes())
        x = load(base, row)
        result, values, c = extract(x, row['calibration']['up'], saved, permutation, v)
        bank.extend(result)
        contacts.extend(c)
        edges.extend((h, *edge) for edge in values)
        if h % 10 == 9:
            print(h+1, flush=True)
    with (out/'intervals.npz').open('xb') as f:
        np.savez(f, edges=np.asarray(edges), contacts=np.asarray(contacts))
    names, _, _ = evaluation(audit, views)
    r = _npz(table/'evaluation.npz', check(table, EVAL)['private'], ('ix', 'y', 'gate', 'scene'))
    ix = r['ix']
    arms = ix[:, :, 0]//34
    require(np.array_equal(np.sort(ix.ravel()), np.arange(3060))
            and (ix//34 == arms[..., None]).all()
            and {tuple(sorted(q)) for q in g} == {tuple(sorted(q)) for q in arms}
            and (ix % 34 == ix[:, :1] % 34).all()
            and (names.ravel()[ix[:, :, 1]] == 'stop').all(), 'dispatch')
    rows = panels(r['ix'], r['y'], r['gate'])[0]['across']
    require((names.ravel()[rows] == ['BLOCK', 'FREE']).all(), 'pair orientation')
    common, summary = analyse(names, bank, contacts, rows, views, scene)
    with (out/'pairs.npz').open('xb') as f:
        np.savez(f, rows=rows, common=common, names=names)
    dump(out/'done.json', dict(parents=[digest(p/'done.json') for p in
                                         (prep, base, geo, source, audit, table)],
                               summary=dump(out/'summary.json', summary),
                               edges=digest(out/'intervals.npz'), pairs=digest(out/'pairs.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
