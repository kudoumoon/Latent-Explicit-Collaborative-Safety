"""C12-C. Observer only. No reference labels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.spatial import (Body, Observation, _frame, _key, _norm2, _target_cells,
                         distances, equal_volume_radius)
from wms.directed import DirectedMemory
from experiments.E4_67C11_value import v3_adapter as v3
from experiments.E4_67C11_value.audit_score import verified
from experiments.E4_67C11_value.intake import dump, load, digest
from experiments.E4_67C11_value.panels import check, A0, A1
from experiments.E4_67C11_value.replay import receipt
from experiments.E4_67C11_value.visibility import _targets

BOUNDS = 'b31f2e9d1e699a0a9a69678a8c94325d475f95c85e65300aaad6bd2b3a19b164'


def flags(expired, outside, conflict):
    return expired.astype(int) + 2*outside + 4*conflict


def active(p, segment, radius):
    return (distances(p, segment) <= radius) & (_norm2(p-segment[0]) <= 9)


def trace(old, obs, direction, event, full, kept, now):
    """Old-source fates. Bits 1 TTL, 2 domain, 4 contradiction. Other causes last."""
    cfg = now.config
    require(cfg.conflict and cfg.ttl == 24 and not event['cap_free'], 'frozen config')
    eye = obs.camera_to_world[:3, 3]
    segment = np.array([eye, eye+.9*direction])
    radius = equal_volume_radius(cfg.radius, float(np.linalg.norm(segment[1]-eye)))
    _, project = _frame(obs, cfg)
    c = Counter()
    for kind, prev, current in [('s', old.surface, now.surface), ('f', old.free, now.free)]:
        surf = kind == 's'
        p = prev['p'] if surf else prev['cell']*cfg.step
        seen, ok, _, diff = project(p)
        deny = ok & ((diff > .03+prev['error']) if surf else (abs(diff) < .01))
        age = obs.tick-prev['t'] > cfg.ttl
        domain = ~active(p, segment, radius)
        code = flags(age, domain, deny)
        require(int(deny.sum()) == event['invalidated' if surf else 'blocked_free'], 'conflict')
        c[kind+'_old'] = len(p)
        if surf:
            require(age.sum() == event['expired'] and
                    (domain & ~deny & ~age).sum() == event['outside'], 'surface exit')

            def key(a):
                return a['t'].astype(np.int64)*4800+a['pixel']
            staged = np.isin(key(prev), key(full.surface))
            retained = np.isin(key(prev), key(current))
            require((~staged | (code == 0)).all() and (~retained | staged).all(), 'surface survivor')
            code[(code == 0) & ~staged] = 8
            code[staged & ~retained] = 9
            c['s_new_kept'] = int((current['t'] == obs.tick).sum())
            c['s_cap_total'] = int(event['cap_surface'])
        else:
            require(domain.sum() == event['free_exit'], 'free exit')

            def sorted_free(a):
                return a[np.argsort(_key(a['cell']))]
            require(np.array_equal(sorted_free(kept), sorted_free(current)), 'pose codec')
            ids = _key(prev['cell'])
            retained = np.isin(ids, _key(current[current['t'] < obs.tick]['cell']))
            refresh = np.isin(ids, _key(current[current['t'] == obs.tick]['cell']))
            require(np.array_equal(retained, (code == 0) & ~refresh), 'free survivor')
            c['f_refresh'] = int(refresh.sum())
            c['f_refresh_expired'] = int((refresh & age).sum())
            c['f_added'] = int((current['t'] == obs.tick).sum()-refresh.sum())
            code[refresh] += 10
        require(np.array_equal(code == 0, retained), 'masks')
        for j, n in enumerate(np.bincount(code, minlength=18)):
            c[f'{kind}_{j}'] = int(n)
        c[kind+'_not_seen_retained'] = int((~seen & retained).sum())
        c[kind+'_nearer_retained'] = int((ok & (diff <= -.01) & retained).sum())
    return c, project, segment, radius


def targets(gl, paths):
    start = _target_cells(np.repeat(gl[-1:, :3, 3], 2, axis=0), Body(), .15)
    bank = [_targets(p)[1] for p in paths]
    require(all(a is not None for a in bank), 'cf poses')
    cells = np.unique(np.vstack([start]+bank), axis=0)
    origin = np.isin(_key(cells), _key(start))
    extra = [np.isin(_key(cells), _key(a)) & ~origin for a in bank]
    require(all(len(a) == int(origin.sum()+m.sum()) for a, m in zip(bank, extra)), 'partition')
    return cells, origin, np.stack(extra)


def follow(x, up, expected, bounds):
    v3._check(x, 'counterfactual', archived=True)
    poses, paths = v3.horizontal(x, up)
    k, depth = v3.reduced(x['K_rgb'], x['depth_m'])
    gl = poses @ v3.CV_GL
    gl[:, 2, 3] = 1.
    valid = (depth > .05) & (depth < 100.)
    memory = DirectedMemory('pose')
    # Observer only. No target cell, query or label enters an update.
    cells, origin, extra = targets(gl, paths)
    keys = _key(cells)
    state = memory.snapshot()
    history = []
    ledger = []
    for j, pose in enumerate(gl):
        if j:
            memory.commit(str(j), gl[j-1:j+1, :3, 3])
            delta = pose[:2, 3]-gl[j-1, :2, 3]
        if not j or np.linalg.norm(delta) == 0:
            delta = -pose[:2, 2]
        direction = np.r_[delta/np.linalg.norm(delta), 0.]
        obs = Observation(j, float(x['t_s'][j]), depth[j], valid[j], k, pose,
                          1., 0., 'SMB-native-z-centres', True)
        event, full, kept = memory._step(obs, direction)
        now = memory.snapshot()
        stats, project, segment, radius = trace(state, obs, direction, event, full, kept, now)
        history.append(dict(stats))
        _, ok, _, diff = project(cells*.15)
        domain = active(cells*.15, segment, radius)
        present = np.isin(keys, _key(now.free['cell']))
        fresh = np.isin(keys, _key(now.free[now.free['t'] == j]['cell']))
        clear = ok & (diff >= .01)
        require(np.array_equal(clear & domain, fresh), 'target write')
        ledger.append(np.stack([clear, domain, ok & (abs(diff) < .01), fresh, present]))
        state = now
    require(state.digest() == expected['v3_log']['state'], 'A1 digest')
    grid = v3.GRIDS[x['depth_m'].shape[1:]]
    redo = [v3._query(state, p, 0, grid) for p in paths]
    require(redo == expected['v3'] and redo[::-1] == [
        v3._query(state, p, 0, grid) for p in paths[::-1]] and
        state.digest() == expected['v3_log']['state'], 'A1 queries')
    trace_array = np.stack(ledger)
    clear, domain, denied, fresh, present = trace_array.transpose(1, 0, 2)
    clock = np.arange(len(gl))[:, None]
    last = np.maximum.accumulate(np.where(fresh, clock, -1), axis=0)
    live = np.vstack((np.zeros_like(origin), present[:-1]))
    expired = clock-np.vstack((np.full_like(last[:1], -1), last[:-1])) > 24
    loss = flags(expired, ~domain, denied)
    require(np.array_equal(present, fresh | (live & (loss == 0))), 'independent cell trace')
    last_loss = np.where(live & ~present, clock, -1).max(0)
    code = np.where(present[-1], 0, np.where(last_loss < 0, 8,
                    loss[last_loss, np.arange(len(cells))]))
    require(np.array_equal(code == 0, present[-1]), 'terminal causes')
    recent = clear[-25:].any(0)
    sampled = clear.any(0)
    for mask, b in [(origin, bounds['bounds_log']['start'])]+[
            (m, row['extra']) for m, row in zip(extra, bounds['bounds'], strict=True)]:
        require(mask.sum() == b['cells'] and (recent & mask).sum() == b['recent']['clear']
                and (sampled & mask).sum() == b['sampled']['clear'], 'A2 cell opportunity')
    for mask, row in zip(extra, redo, strict=True):
        require(((origin | mask) & ~present[-1]).sum() == row['missing'], 'A1 missing')
    return dict(history=history, state=state.digest()), dict(
        cells=cells, origin=origin, extra=extra, trace=trace_array, code=code)


def one(job):
    out, base, i, record, expected, bound = job
    x = load(base, record)
    log, arrays = follow(x, record['calibration']['up'], expected, bound)
    name = f'{i:04d}'
    with (out/(name+'.npz')).open('xb') as f:
        np.savez_compressed(f, **arrays)
    return dict(index=i, log=dump(out/(name+'.json'), log), data=digest(out/(name+'.npz')))


def main(out, base, geo, bounds):
    pins = [A0, A1, BOUNDS]
    for src, pin in zip([base, geo, bounds], pins):
        check(src, pin)
    records = receipt(base)
    g = verified(base, geo, records, 'geometry')
    b = verified(base, bounds, records, 'bounds')
    jobs = [(out, base, i, r, g[i], b[i]) for i, r in enumerate(records)
            if r['protocol'] == 'counterfactual']
    require(len(jobs) == 90, 'cf histories')
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(one, jobs, chunksize=1):
            rows.append(row)
            print(len(rows), row['index'], flush=True)
    dump(out/'done.json', dict(parents=pins, workers=4, rows=rows))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
