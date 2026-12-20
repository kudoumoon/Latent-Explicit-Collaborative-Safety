"""A bounded reread of actual sensor rays. No change to the stored V3 snapshot."""
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.E4_27_binding.bind import DirectedMemory, b, frames, scene
from experiments.E4_29_increment.run import SEEDS, WORLDS, SIDES, bits, check, digest, table, write
from experiments.E4_30_decode.score import references
from wms.history_address import address
from wms.revisit_support import GRID, project, support
from wms.spatial import _frame, Config

OLD = Path('docs/goal/E4_33/data')
PIN = '80ddaa85f12b511b10e946e55743862c055a374166246db990d79a04eace0684'
ARMS = ('retained', 'indexed', 'fixed', 'observed')


def active(points, dx):
    new, u, v = project(points, dx)
    keep = new & ~project(points, 0.)[0]
    cells = (v[keep]//16).astype(int)*52+(u[keep]//16).astype(int)
    return keep, cells


def choose(surface, dx):
    keep, cells = active(surface['p'], dx)
    counts = Counter(t for t, c in set(zip(surface['t'][keep].tolist(), cells.tolist())))
    result = []
    for tick in sorted(counts, key=lambda t: (-counts[t], t)):
        if result and (result[0]+3)//4 == (tick+3)//4:
            continue
        result.append(tick)
        if len(result) == 2:
            break
    return result


def sensor(history, tick):
    f = history[tick]
    check(f.tick == tick and f.depth.shape == (60, 80) and f.valid.all()
          and np.isfinite(f.depth).all() and f.meters_per_unit == 1, 'sensor')
    measured = _frame(f, Config())[0]
    check(len(measured) == 4800, 'sensor count')
    return measured


def token(surface):
    return np.ravel_multi_index(address(surface['t'], surface['pixel']).T, GRID)


def collect(history, surface, ticks, dx, observed):
    parts = [sensor(history, tick) for tick in ticks]
    if not observed:
        parts.append(surface)
    combined = np.concatenate(parts)
    uid = combined['t']*4800+combined['pixel']
    ids, ix = np.unique(uid, return_index=True)
    rows = combined[ix]
    fraction, _ = active(rows['p'], dx)
    # Outside this mask the original E4.33 routine also drops the measurement.
    rows = rows[fraction]
    cell_list = support(rows['p'], token(rows), dx)
    _, targets = active(rows['p'], dx)
    trace = np.stack((ids[fraction], token(rows), targets), 1)
    trace_hash = digest(trace.astype('<i8').tobytes()+rows['p'][:, 1].astype('<f8').tobytes())
    opposite = rows[::-1]
    check(cell_list == support(opposite['p'], token(opposite), dx), 'ray ordering')
    return dict(ticks=ticks, bytes=sum(history[t].depth.nbytes for t in ticks),
                points=len(ix), projected=ids[fraction].tolist(), cells=cell_list,
                trace=trace_hash, aux_bytes=sum(history[t].valid.nbytes+history[t].K.nbytes+
                                                history[t].camera_to_world.nbytes for t in ticks))


def generate():
    commands = []
    for seed, world in product(SEEDS, WORLDS):
        history = frames(seed, world)
        memory = DirectedMemory('pose')
        audit = b._bounded(memory, history, {})
        snapshot = memory.snapshot()
        for side in SIDES:
            check(not snapshot.reason and snapshot.digest() == audit['digest'], 'V3')
            dx = float(scene.positions(side)[8])
            selected = choose(snapshot.surface, dx)
            check(selected == choose(snapshot.surface[::-1], dx), 'index order')
            arms = {}
            for name, ticks in zip(ARMS, ([], selected, [4, 8], list(range(13))), strict=True):
                start = time.perf_counter_ns()
                result = collect(history, snapshot.surface, ticks, dx, name == 'observed')
                arms[name] = dict(**result, elapsed_ns=time.perf_counter_ns()-start)
            check(snapshot.digest() == audit['digest'], 'retained change')
            commands.append(dict(seed=seed, world=world, side=side, dx=dx, arms=arms,
                                 snapshot=audit['digest'], v3_bytes=audit['payload_bytes']))
        print(seed, world, flush=True)
    check(len(commands) == 96, 'census')
    return commands


def first_surface(points, room, sign, camera, present):
    # A side-face point is the first hit only if no room boundary or slab
    # precedes it on its continuous ray from the commanded eye.
    x, y, z = points.T
    check((y > 0).all(), 'front only')
    if not present:
        return np.zeros(len(points), dtype=bool)
    dx, dz = (x-camera)/y, (z-1)/y
    possible = ((abs(x-sign*room.near) <= 1e-7) & (y >= -.35) & (y <= room.end)
                & (z >= 0) & (z <= room.ceiling) & (sign*dx > 0))
    idx = np.flatnonzero(possible)
    hit = np.zeros(len(points), dtype=bool)
    if len(idx):
        horizontal = (sign*room.half_width-camera)/dx[idx]
        wall = (sign*room.near-camera)/dx[idx]
        vertical = np.full(len(idx), np.inf)
        np.divide(np.where(dz[idx] > 0, room.ceiling-1., -1.), dz[idx],
                  where=dz[idx] != 0, out=vertical)
        nearest = np.minimum(np.minimum(wall, horizontal), np.minimum(vertical, room.front))
        hit[idx] = abs(nearest-y[idx]) <= 1e-7
    return hit


def count(arm, surface, room, sign, camera, present, weights):
    selected = surface[np.array(arm['projected'], dtype=int)]
    points = selected['p']
    token_ids = token(selected)
    keep, cells = active(points, camera)
    check(keep.all() and np.array_equal(np.unique(cells), [r['cell'] for r in arm['cells']]),
          'target cells')
    trace = np.stack((np.array(arm['projected'], dtype=int), token_ids, cells), 1)
    check(arm['trace'] == digest(trace.astype('<i8').tobytes()+points[:, 1].astype('<f8').tobytes()),
          'sealed ray identity')
    hit = first_surface(points, room, sign, camera, present)
    v, u = divmod(cells, 52)
    census = np.zeros((8, 1560), dtype=int)
    checked = []
    for r in arm['cells']:
        j = r['cell']
        a, c = divmod(j, 52)
        close = (abs(v-a) <= 1) & (abs(u-c) <= 1) & (abs(points[:, 1]-r['y']) <= .05)
        check(np.unique(token_ids[close]).tolist() == r['tokens'], 'token trace')
        direct = np.unique(token_ids[close & hit & (cells == j)])
        good = close & hit & bool(len(direct))
        valid = np.unique(token_ids[good])
        cross = np.unique(valid//1560)
        locations = np.unique(valid % 1560)
        # Same optical ray at mirrored history ticks is one geometric sample.
        t = selected['t'][good]
        distinct = np.unique(np.minimum(t, 12-t)*4800+selected['pixel'][good])
        census[:, j] = [len(r['tokens']), len(valid), len(r['times']), len(cross),
                        len(r['direct']), len(direct), len(locations), len(distinct)]
        if len(valid):
            checked.append([j, valid.tolist()])
    stats = {}
    for name, values in zip(('nominal', 'verified', 'times', 'verified_times', 'direct',
                             'verified_direct', 'spatial', 'rays'), census, strict=True):
        pixels = int(weights[values >= 2].sum())
        matched = int(((weights > 0) & (values >= 2)).sum())
        stats[name] = dict(matched=matched, covered=pixels, fraction=pixels/int(weights.sum()),
                           enough=bool(matched >= 2 and 10*pixels >= weights.sum()))
    if not present:
        for field in ('verified', 'verified_times', 'verified_direct', 'spatial', 'rays'):
            stats[field] = None
    return stats, checked


def evaluate(body, out):
    # Only the evaluation step opens the target ledger and reference pixels.
    from experiments.E4_29_increment.run import LEDGERS
    reference, pin = LEDGERS[0]
    source = (Path('E4 v1/outputs')/reference/'events.jsonl').read_bytes()
    check(digest(source) == pin, 'targets')
    targets = table(list(map(json.loads, source.splitlines())), 'target', 'seed side bit')
    panel = Path(os.environ['PANEL'])
    weights = {}
    for s, side in product(SEEDS, SIDES):
        off, on = references(panel, targets, s, side)
        weights[s, side] = (off[8] != on[8]).any(2).reshape(30, 16, 52, 16).sum((1, 3)).ravel()
    scores, traces = [], []
    previous = (OLD/'requests.jsonl').read_bytes()
    check(digest(previous) == PIN, 'E4.33 support')
    for row, frozen in zip(map(json.loads, body.splitlines()),
                           map(json.loads, previous.splitlines()), strict=True):
        check(all(row[k] == frozen[k] for k in ('seed', 'world', 'side', 'snapshot'))
              and row['dx'] == frozen['dx'][1] and row['arms']['retained']['cells'] == frozen['cells'][1],
              'E4.33 drift')
        s, w, side = row['seed'], row['world'], row['side']
        history = frames(s, w)
        sensor_bank = np.concatenate([sensor(history, t) for t in range(13)])
        room = b._room(s, 'O')
        for name, arm in row['arms'].items():
            keys = dict(seed=s, world=w, side=side, arm=name, bit=bits(w, side))
            mask = weights[s, side]
            stats, trace = count(arm, sensor_bank, room, scene._SIGN[side], row['dx'],
                                 keys['bit'], mask)
            traces.append(dict(**keys, verified=trace))
            scores.append(dict(**keys, pixels=int(mask.sum()), ticks=arm['ticks'],
                               bytes=arm['bytes'], points=arm['points'], elapsed_ns=arm['elapsed_ns'],
                               aux_bytes=arm['aux_bytes'], v3_bytes=row['v3_bytes'],
                               **stats))
    write(out, 'coverage.jsonl', scores)
    write(out, 'checks.jsonl', traces)
    return scores


def report(scores):
    draws = np.random.default_rng(437).integers(12, size=(10000, 12))
    result, adequate = {}, []
    for name in ARMS:
        arm = [r for r in scores if r['arm'] == name]
        check(len(arm) == 96, 'arm')
        required = {'retained': 0, 'indexed': 13, 'fixed': 2, 'observed': 13}[name]
        shared = sum(len({t for r in arm if r['seed'] == s and r['world'] == w for t in r['ticks']})
                     for s, w in product(SEEDS, WORLDS))
        info = dict(resident_depth=required*38400, resident_aux=required*(4800+8*(9+16)),
                    read_aux_bytes=sum(v['aux_bytes'] for v in arm),
                    shared_depth_bytes=shared*38400, shared_aux_bytes=shared*5000,
                    peak_v3=max(v['v3_bytes'] for v in arm), depth_bytes=int(sum(v['bytes'] for v in arm)),
                    mean_points=float(np.mean([v['points'] for v in arm])),
                    mean_ms=float(np.mean([v['elapsed_ns'] for v in arm]))*1e-6,
                    reads=dict(Counter(len(v['ticks']) for v in arm)))
        for bit, label in [(0, 'open'), (1, 'wall')]:
            sub = [[r for r in arm if r['bit'] == bit and r['seed'] == s] for s in SEEDS]
            check(all(len(g) == 4 for g in sub), 'layout quota')
            metrics = {}
            for key in ('nominal', 'verified', 'times', 'verified_times', 'direct', 'verified_direct',
                        'spatial', 'rays'):
                if sub[0][0][key] is None:
                    metrics[key] = None
                    continue
                values = np.array([[r[key]['fraction'] for r in g] for g in sub])
                avg = values.mean(1)
                qualified = [s for s, g in zip(SEEDS, sub) if all(r[key]['enough'] for r in g)]
                metrics[key] = dict(mean=float(avg.mean()), qualified=qualified, layouts=avg.tolist(),
                                    ci95=np.percentile(avg[draws].mean(1), [2.5, 97.5]).tolist(),
                                    zero=int((values == 0).sum()))
            info[label] = metrics
        result[name] = info
        info['joint'] = sorted(set(info['wall']['nominal']['qualified'])
                               & set(info['wall']['verified']['qualified']))
        if name in ('indexed', 'fixed') and len(info['joint']) >= 8:
            adequate.append(name)
    contrasts = {}
    for a, b in [('indexed', 'retained'), ('fixed', 'retained'), ('observed', 'retained'),
                 ('indexed', 'fixed')]:
        diff = np.subtract(result[a]['wall']['verified']['layouts'], result[b]['wall']['verified']['layouts'])
        contrasts[a+'-'+b] = dict(mean=float(diff.mean()),
                                  ci95=np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist())
    result['contrasts'] = contrasts
    result['next'] = min(adequate, key=lambda k: (result[k]['depth_bytes'], k != 'fixed')) if adequate else None
    return result


def main():
    start = time.monotonic()
    out = Path(os.environ['E4_OUT'])
    check(not any(out.iterdir()), 'empty root')
    write(out, 'requests.jsonl', generate())
    body = (out/'requests.jsonl').read_bytes()
    pin = digest(body)
    write(out, 'seal.json', dict(sha256=pin, previous=PIN, count=96))
    print('sealed', pin, flush=True)
    scores = evaluate(body, out)
    summary = report(scores)
    check(pin == digest((out/'requests.jsonl').read_bytes()), 'mutation')
    summary.update(seconds=time.monotonic()-start, requests=pin, numpy=np.__version__)
    write(out, 'summary.json', summary)


if __name__ == '__main__':
    main()
