"""Offline surface provenance for the frozen E2.06-R2 horizontal slice."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from wms.camera import backproject
from wms.evidence import AXIS, GRID, RADIUS, STEP, Memory, Scan, sense
from wms.sweep import state

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/E2_06_range'))
from field import CFG, D, compact, mask, query, squared
from spare import extras

WIDTH, ROW = 96, 36
BUDGET = CFG['budget']
assert BUDGET == [1600, 48] and CFG['policies']['WIDE'] == ['W'] * 3
INPUT = ('raw', 'sensor', 'dedup', 'write')
# Compare previous committed points plus incoming measurements as they pass
# the filters. The primary-only snapshots are separate diagnostic branches.
CHAIN = ('visible', 'radius3', 'first_pixel', 'write_radius', 'retain_radius',
         'update', 'primary_capacity', 'spread_selection', 'committed')


def project(frame):
    """Use the same corrected principal point as stress.cluster, on a copy."""
    k = frame['K'].copy()
    k[0, 2] = 48.
    assert frame['valid'].shape == (72, WIDTH)
    valid = np.zeros_like(frame['valid'])
    valid[ROW] = frame['valid'][ROW]
    p = backproject(dict(frame, K=k, valid=valid), stride=1)
    assert np.isfinite(p['points']).all()
    return dict(frame, K=k), p['points'], p['pixels'][:, 0]


def sample(frame, t, xyz, reverse):
    frame, points, u = project(frame)
    scan = sense(frame, t)
    raw = t * WIDTH + u
    xyz[raw] = points
    sensor = raw[np.sum((points[:, :2] - scan.eye)**2, axis=1) <= RADIUS**2]
    xy = xyz[sensor, :2]
    bins = np.rint(xy / STEP).astype(int) + len(AXIS) // 2
    code = np.ravel_multi_index(bins.T, (len(AXIS),) * 2)
    cells, first = np.unique(code, return_index=True)
    assert np.array_equal(cells, scan.cells) and np.array_equal(xy[first], scan.points)
    if reverse:
        # Change traversal only. Pixel coordinates, depths and free rays stay fixed.
        _, first = np.unique(code[::-1], return_index=True)
        first = len(code) - 1 - first
    dedup = sensor[first]
    keep = mask(xyz[dedup, :2], scan.eye, 'W', t)
    free = scan.free[mask(GRID[scan.free], scan.eye, 'W', t)]
    write = dedup[keep]
    return Scan(free, cells[keep], xyz[write, :2], scan.eye, t), dict(
        raw=raw, sensor=sensor, dedup=dedup, write=write)


def step(primary, previous, scan, indices, xyz, provenance):
    """Instrument field.advance and spare.replay without exposing diagnostics to either."""
    t, eye = scan.tick, scan.eye
    provenance.update({(t, c): i for c, i in zip(scan.cells, indices['write'])})

    def ids(m):
        result = np.fromiter((provenance[s, c] for s, c in zip(m.ot, m.cells)), dtype=int)
        assert np.array_equal(m.xy, xyz[result, :2])
        return result

    old = ids(previous)
    for dest, src in zip(CHAIN[:4], INPUT):
        indices[dest] = np.concatenate((old, indices[src]))
    inside = mask(previous.xy, eye, 'W', t)
    indices['retain_radius'] = np.concatenate((old[inside], indices['write']))

    # Primary branch, exactly as WIDE. Memory.write also clips history at 3 m.
    primary.write(scan)
    indices['merged_primary'] = ids(primary)
    f = mask(GRID[primary.free], eye, 'W', t)
    b = mask(primary.xy, eye, 'W', t)
    primary.free, primary.ft = primary.free[f], primary.ft[f]
    primary.cells, primary.ot, primary.xy = primary.cells[b], primary.ot[b], primary.xy[b]
    indices['retained_primary'] = kept = ids(primary)
    current = compact(primary, eye, D[0], (-20, 0, 20), 'UNION', BUDGET)
    indices['compact_primary'] = main = ids(current)

    # Eligibility views before/after pruning primary cells. These are diagnostic
    # supersets only. No point discarded on an earlier tick can return here.
    def eligible(m):
        loc = np.searchsorted(m.cells, previous.cells)
        i = np.flatnonzero(inside & (loc < len(m.cells)))
        j = loc[i]
        valid = ((m.cells[j] == previous.cells[i]) & (m.ot[j] > previous.ot[i])
                 & (np.sum((previous.xy[i] - m.xy[j])**2, axis=1) > 0))
        return i[valid]

    indices['update'] = np.concatenate((kept, old[eligible(primary)]))
    indices['primary_capacity'] = np.concatenate((main, old[eligible(current)]))
    chosen = extras(previous, current, eye, 'spread', len(main) + len(old))
    indices['spread_selection'] = np.concatenate((main, old[chosen]))
    idx = extras(previous, current, eye, 'spread', BUDGET[1])
    assert np.array_equal(idx, chosen[:BUDGET[1] - len(main)])
    combined = Memory()
    combined.free, combined.ft = current.free, current.ft
    for key in ('cells', 'ot', 'xy'):
        data = np.concatenate((getattr(current, key), getattr(previous, key)[idx]))
        setattr(combined, key, data)
        setattr(current, key, data[:len(main)])
    indices['committed'] = ids(combined)
    event = dict(t=t, primary=current.digest(), snapshot=combined.digest(),
                 payload=sum(x.nbytes for x in vars(combined).values()),
                 spare=len(idx), surface=len(combined.cells))
    assert event['payload'] <= 20544 and len(combined.free) <= 1600 and len(combined.cells) <= 48
    return current, combined, event


def replay(frames, reverse=False):
    xyz = np.full((len(frames) * WIDTH, 3), np.nan)
    primary, combined = Memory(), Memory()
    provenance, history, events = {}, [], []
    for t, frame in enumerate(frames):
        scan, indices = sample(frame, t, xyz, reverse)
        primary, combined, event = step(primary, combined, scan, indices, xyz, provenance)
        events.append(event)
        history.append(indices)
    return xyz, history, events, primary, combined


def nearest(ids, distances):
    if not len(ids):
        return dict(n=0, gap=None, t=None, u=None, hit=False)
    pixel = int(ids[distances[ids].argmin()])
    gap = float(np.sqrt(distances[pixel]) - .25)
    t, u = divmod(pixel, WIDTH)
    return dict(n=len(ids), gap=gap, t=t, u=u, hit=state(gap) == 'PENETRATION')


def transitions(history):
    """Count threshold losses on the combined path, including fleeting arrivals."""
    events = []
    present = False
    for t, stages in enumerate(history):
        for name in CHAIN:
            hit = stages[name]['hit']
            if present != hit:
                assert (name == 'visible') == hit
                kind = 'loss' if present else 'recovery' if events else 'first'
                events.append((t, name, kind))
            present = hit
    losses = [e for e in events if e[2] == 'loss']
    recoveries = sum(e[2] == 'recovery' for e in events)
    if not events:
        pattern = 'raw_insufficient'
    elif recoveries:
        pattern = 'recovered_hit' if present else 'repeated_loss'
    else:
        pattern = 'retained_hit' if present else losses[0][1]
    return dict(pattern=pattern, losses=len(losses), recoveries=recoveries,
                changes='|'.join(f'{t}.{name}.{kind}' for t, name, kind in events))


def diagnose(playback, angle, gpu=None):
    xyz, history, events, primary, combined = playback
    raw = np.concatenate([f['raw'] for f in history])
    points = xyz[raw]
    distance2 = squared(np.ascontiguousarray(points[:, :2]), D[angle])
    gap = np.sqrt(distance2) - .25
    assert np.isfinite(gap).all()
    if gpu is not None:
        segment = np.broadcast_to(np.r_[D[angle], 0.], points.shape)
        gpu.append((points, segment, gap))
    distances = np.full(len(xyz), np.nan)
    distances[raw] = distance2
    series = [{k: nearest(v, distances) for k, v in f.items()} for f in history]
    # Offline history envelopes are never fed back to the replay.
    summary = {k: nearest(np.concatenate([f[k] for f in history]), distances) for k in INPUT}
    summary['primary'] = series[-1]['compact_primary']
    summary['committed'] = series[-1]['committed']
    last, result = query(primary, angle), query(combined, angle)
    assert last['missing'] == result['missing']
    assert primary.digest() == events[-1]['primary'] and combined.digest() == events[-1]['snapshot']
    for key, answer in [('primary', last), ('committed', result)]:
        witness = summary[key]
        assert witness['t'] == answer['source'] and witness['gap'] == answer['gap']
        assert witness['hit'] == (answer['decision'] == 'REJECT')
    # door.query tests every stored surface. Its argmin is also the final witness.
    row = dict(**transitions(series), **result, last_decision=last['decision'],
               last_gap=last['gap'], last_source=last['source'],
               last_observed=last['observed'], last_missing=last['missing'])
    for key, witness in summary.items():
        row.update({f'{key}_{k}': v for k, v in witness.items()})
    losses = [(t, i) for t, stages in enumerate(series) for i in range(1, len(CHAIN))
              if stages[CHAIN[i - 1]]['hit'] and not stages[CHAIN[i]]['hit']]
    assert len(losses) == row['losses']
    row['last_loss_t'] = losses[-1][0] if losses else None
    row['last_loss_stage'] = CHAIN[losses[-1][1]] if losses else None
    for label, offset in [('before', -1), ('after', 0)]:
        witness = series[losses[-1][0]][CHAIN[losses[-1][1] + offset]] if losses else {}
        for key in ('gap', 't', 'u'):
            row[f'{label}_loss_{key}'] = witness.get(key)
    assert row['raw_hit'] == (row['pattern'] != 'raw_insufficient')
    return row, series


def stats(rows):
    leaks = [r for r in rows if r['decision'] == 'PASS']
    return dict(n=len(rows), last_leaks=sum(r['last_decision'] == 'PASS' for r in rows),
                spread_leaks=len(leaks), unknown=sum(r['decision'] == 'UNKNOWN' for r in rows),
                saved=sum(r['last_decision'] == 'PASS' and r['decision'] != 'PASS' for r in rows),
                added=sum(r['last_decision'] != 'PASS' for r in leaks),
                misses={k: sum(not r[k + '_hit'] for r in rows)
                        for k in (*INPUT, 'primary', 'committed')},
                patterns=Counter(r['pattern'] for r in rows),
                leak_patterns=Counter(r['pattern'] for r in leaks))


def summarize(rows):
    return dict(all=stats(rows),
                side={k: stats([r for r in rows if r['side'] == k]) for k in ('same', 'opposite')},
                world={k: stats([r for r in rows if (r['angle'] > 0) == (k == 'positive')])
                       for k in ('positive', 'negative')},
                turn={str(s): {k: stats([r for r in rows if r['sign'] == s and r['side'] == k])
                               for k in ('same', 'opposite')} for s in (-1, 1)})
