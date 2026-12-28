"""C18-F. One block per history. Arrival support under stated persistence and speed."""
from pathlib import Path
import json
import sys

import numpy as np

from wms.evidence_lifetime import Ledger, Movement
from wms.safemove import require
from wms.spatial import Body, EPS, distances
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz, _checked
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import replay
from . import panel, stress

ERR = 1.e-7
R = Body.radius-EPS-ERR
SPEED = .1
V = (0., SPEED)
SCENARIOS = ('inward', 'fixed', 'outward')
COMPRESS = ('M1', 'M4', 'S4', 'full')
ORIGIN = (0., 0., 1.)


def scores(a, read):
    values = {k: read[k+'_tile'].sum(-1) for k in ('H', 'E', 'opposite_H', 'RGB')}
    n = len(a['ids'])
    s, j = np.divmod(read['H_risk'].reshape(n, 6).argmax(1), 3)
    best = np.zeros_like(values['H'])
    best[np.arange(n), s, read['H_rank'][np.arange(n), s, j]] = 1.
    values.update(alarm=best, gap=-a['gap'][..., -1], coarse=a['low'].sum(-1))
    return {k: v.reshape(n, 18) for k, v in values.items()}


def intervals(xyz, motions):
    """Independent vectorized strict inequality. Rows are speed, action, pixel."""
    offset = np.asarray(ORIGIN)-xyz
    offset[:, 2] = np.maximum(abs(offset[:, 2])-Body.half, 0.)
    speed = np.array(V)[:, None, None]
    radius = R-speed*(12-8)/24
    norm = np.sum(motions**2, axis=-1)
    a = norm[None, :, None]-speed**2
    require((a > 0.).all() and (radius-speed > 0.).all(), 'positive-radius protocol')
    b = (motions @ offset[:, :2].T)[None]+radius*speed
    c = np.sum(offset**2, -1)[None, None]-radius**2
    disc = b*b-a*c
    root = np.sqrt(np.maximum(0., disc))
    lo, hi = np.maximum(0., (-b-root)/a), np.minimum(1., (-b+root)/a)
    ok = (disc > 0) & (lo < hi)
    return np.where(ok, lo, np.inf), np.where(ok, hi, -np.inf)


def compress(xyz, side, axes, lower):
    """Reference write from one measured block, independent of the realized action."""
    hit = np.isfinite(lower).any(-1).reshape(2, 2, 3)
    require((np.diff(hit.astype(int), axis=-1) >= 0).all(), 'nested exposure')
    closest = [int(distances(xyz, d.path(axes[side], length), Body.half).argmin())
               for length in d.LENGTHS]
    first = lower[0, 3*side+2]
    leading = int(first.argmin()) if np.isfinite(first).any() else closest[-1]
    structural = []
    for speed, direction in np.ndindex(2, 2):
        cover = hit[speed, direction]
        if cover.any():
            j = direction*3+int(cover.argmax())
            structural.append(int(lower[speed, j].argmin()))
    return [[leading], sorted(set([leading, *closest])), sorted(set(structural))]


def query(xyz, keep, source, motions, speed):
    memory = Ledger(capacity=4, archive=0)
    for pixel in keep:
        memory.point(str(pixel), xyz[pixel], source=source, observed_s=8/24,
                     speed_mps=speed, persistent=True, error_m=ERR)
    moves = [Movement(ORIGIN, (*motion, 1.), 1.) for motion in motions]
    rows = [memory.query(m, decision_s=12/24) for m in moves]
    require(rows == [memory.query(m, decision_s=12/24) for m in moves[::-1]][::-1],
            'candidate contamination')
    lo = np.full((6, len(keep)), np.inf)
    hi = np.full_like(lo, -np.inf)
    for j, line in enumerate(rows):
        require([int(s.key) for s in line] == keep and all(s.source == source for s in line),
                'ledger provenance')
        for i, proof in enumerate(line):
            if proof.guaranteed is not None:
                lo[j, i], hi[j, i] = proof.guaranteed
    return lo, hi


def block(depth, pose, axes, address):
    row, col = divmod(int(address), 26)
    v, u = np.indices((32, 32))
    v, u = v+row*32, u+col*32
    return d.unproject(u, v, depth[v, u], pose)


def write(folder, a):
    _, _, records = stress.inputs(folder)
    shape = (108, 18, 4, 2, 6)
    earliest = np.full(shape, np.inf)
    latest = np.full(shape, -np.inf)
    chosen = np.full((108, 18, 3, 4), -1, int)
    for i, r in enumerate(records):
        image = _npz(folder/f'new{i:03d}.npz', r['audit'], ('fresh',))['fresh']
        axes = a['axes'][i]
        motions = (axes[:, None]*np.array(d.LENGTHS)[None, :, None]).reshape(6, 2)
        for k, address in enumerate(a['ids'][i].ravel()):
            xyz = block(image, a['pose'][i], axes, address)
            low, high = intervals(xyz, motions)
            earliest[i, k, -1], latest[i, k, -1] = low.min(-1), high.max(-1)
            side = k//9
            for l, keep in enumerate(compress(xyz, side, axes, low)):
                chosen[i, k, l, :len(keep)] = keep
                for m, speed in enumerate(V):
                    lower, upper = query(xyz, keep, f'{i}/8/{address}', motions, speed)
                    require(np.allclose(lower, low[m][:, keep], atol=1e-9, rtol=0.)
                            and np.allclose(upper, high[m][:, keep], atol=1e-9, rtol=0.),
                            'integer and vectorized interval disagreement')
                    earliest[i, k, l, m] = lower.min(-1, initial=np.inf)
                    latest[i, k, l, m] = upper.max(-1, initial=-np.inf)
    h = np.isfinite(earliest)
    require((h[..., 1, :] <= h[..., 0, :]).all() and (h[:, :, 0] <= h[:, :, 1]).all()
            and (h[:, :, 1] <= h[:, :, -1]).all() and np.array_equal(h[:, :, 2], h[:, :, -1]),
            'compression / speed nesting')
    for s in (0, 1):
        k, j = slice(9*s, 9*s+9), slice(3*s, 3*s+3)
        require(np.array_equal(h[:, k, 0, 0, j], h[:, k, -1, 0, j]), 'M1 own side')
    return dict(earliest=earliest, latest=latest, chosen=chosen)


def reference(w, original_sides, speed):
    """All surviving cylinders. Return one interval per action after verifying exclusivity."""
    result = []
    gap = []
    velocity = speed*w.axes[original_sides]
    for s, axis in enumerate(w.axes):
        for length in d.LENGTHS:
            v = velocity-length*axis
            a = np.sum(v*v, -1)
            b = np.sum(w.centers*v, -1)
            c = np.sum(w.centers**2, -1)-(w.radii+Body.radius-EPS)**2
            t = np.clip(-b/a, 0., 1.)
            margin = np.linalg.norm(w.centers+t[:, None]*v, axis=1)-w.radii-Body.radius
            gap.append(margin.min())
            root = np.sqrt(np.maximum(0., b*b-a*c))
            lo = np.maximum(0., (-b-root)/a)
            hi = np.minimum(1., (-b+root)/a)
            hit = (hi > lo) & (b*b > a*c)
            require(hit.sum() <= 1 and all(j == s for j in original_sides[hit])
                    and hit.any() == (margin.min() < -EPS), 'analytic score')
            if hit.any():
                idx = int(np.flatnonzero(hit)[0])
                centre = np.linalg.norm(w.centers[idx])
                size = w.radii[idx]+Body.radius-EPS
                same = np.clip(np.array([centre-size, centre+size])/(length-speed), 0., 1.)
                require(np.allclose(same, [lo[idx], hi[idx]], atol=1e-9, rtol=0.), 'axial time')
                result.append(same)
            else:
                result.append([np.inf, -np.inf])
    return np.array(result), np.array(gap)


def truth(folder, a):
    m, _, records = stress.inputs(folder)
    labels = json.loads(_checked(folder/'truth.json', m['truth']))
    intervals_true, gaps = [], []
    error = 0.
    for i, r in enumerate(records):
        scene = labels[i]
        w, travel = panel.setup(scene['group'])
        event = scene['event']
        last = panel.at(w, event, travel, 12)
        sides = np.array([s for s in range(2) if event != 'remove'+str(s)])
        require(np.array_equal(w.axes, a['axes'][i]), 'world registration')
        grid = _npz(folder/f'new{i:03d}.npz', r['audit'], ('fresh',))['fresh']
        for address in a['ids'][i].ravel():
            xyz = block(grid, a['pose'][i], w.axes, address)
            dist = abs(np.linalg.norm(xyz[:, None, :2]-last.centers, axis=-1)-last.radii).min(-1)
            wall = abs(abs(xyz[:, :2])-3.).min(-1)
            surface = np.minimum.reduce([dist, wall, abs(xyz[:, 2]), abs(xyz[:, 2]-2.6)])
            error = max(error, float(surface.max()))
        rows, gap = zip(*(reference(last, sides, v) for v in (-SPEED, 0., SPEED)), strict=True)
        require(np.allclose(np.array(scene['gap']).ravel(), gap[1], rtol=0., atol=1.e-12)
                and np.array_equal(np.array(scene['y']).ravel(),
                                   np.where(gap[1] < -EPS, 'PENETRATION',
                                            np.where(gap[1] > EPS, 'FREE', 'CONTACT'))),
                'E1 independent reference')
        intervals_true.append(rows)
        gaps.append(gap)
    require(error <= ERR, 'measurement error budget')
    return np.stack(intervals_true), np.stack(gaps), error


def summarize(priorities, evidence, true, gaps, a):
    lo, hi = evidence['earliest'], evidence['latest']
    valid = np.isfinite(lo)
    sides = np.arange(18)//9
    other = sides[:, None] != np.arange(6)//3
    require((valid == np.isfinite(hi)).all(), 'both endpoints')
    report = dict(ties={}, usage={}, worlds={}, cross_side=int((valid[:, :, -1, 0] & other).sum()))
    histories = np.arange(len(lo))
    for k, scores_ in priorities.items():
        report['ties'][k] = int(((scores_ == scores_.max(1, keepdims=True)).sum(1) > 1).sum())
    for j, compression in enumerate(COMPRESS[:-1]):
        slots = (evidence['chosen'][:, :, j] >= 0).sum(-1)
        full = lo[:, :, -1]
        m = lo[:, :, j]
        comparable = np.isfinite(m)
        delay = m[comparable]-full[comparable]
        report['usage'][compression] = dict(histogram=np.bincount(slots.ravel(), minlength=5).tolist(),
                                             count=int(comparable.sum()),
                                             later=int((delay > 1e-9).sum()),
                                             max_delay=float(delay.max()) if delay.size else None)
    for f, world in enumerate(SCENARIOS):
        unsafe = np.isfinite(true[:, f, :, 0])
        require(np.array_equal(unsafe, gaps[:, f] < -EPS), 'reference margin')
        lower, upper = true[:, f, :, 0], true[:, f, :, 1]
        timing_bad = valid & ((lo < lower[:, None, None, None]-1.e-9)
                              | (hi > upper[:, None, None, None]+1.e-9))
        require(not timing_bad[..., 1, :].any(), 'bounded certificate exceeds actual time')
        if world == 'fixed':
            require(not timing_bad[..., 0, :].any(), 'static certificate exceeds actual time')
        result = dict(danger=int(unsafe.sum()), contact=int((abs(gaps[:, f]) <= EPS).sum()),
                      free=int((gaps[:, f] > EPS).sum()), policies={})
        for m, assumption in enumerate(('static', 'bounded')):
            h = valid[:, :, -1, m]
            count = (h & unsafe[:, None]).sum(-1)
            ceiling = dict(best_block=int(count.max(1).sum()),
                           per_action=int((h.any(1) & unsafe).sum()),
                           random=float(count.mean(1).sum()))
            rows = {}
            for name, weights in priorities.items():
                idx = weights.argmax(1)
                layer = {}
                for j, version in enumerate(COMPRESS):
                    hit = valid[histories, idx, j, m]
                    bad = timing_bad[histories, idx, j, m]
                    times = lo[histories, idx, j, m]
                    correct = hit & unsafe & ~bad
                    latency = times[correct]-lower[correct]
                    value = dict(proofs=int(hit.sum()), true_danger=int((hit & unsafe).sum()),
                                 no_proof=int((~hit).sum()),
                                 unproved_danger=int((~hit & unsafe).sum()),
                                 false_contact=int((hit & (abs(gaps[:, f]) <= EPS)).sum()),
                                 false_free=int((hit & (gaps[:, f] > EPS)).sum()),
                                 wrong_time_on_danger=int((bad & unsafe).sum()),
                                 valid=int(correct.sum()),
                                 mean_lag=float(latency.mean()) if latency.size else None,
                                 layout=correct.reshape(12, -1).sum(1).tolist())
                    if world == 'fixed':
                        value['original_miss_covered'] = int((correct & (a['base'].reshape(-1, 6)
                                                                       == 'PASS')).sum())
                    layer[version] = value
                rows[name] = layer
            result['policies'][assumption] = dict(ceiling=ceiling, sources=rows)
        report['worlds'][world] = result
    return report


def main(out, folder, scored, pin):
    m = check(scored, pin)
    require(m['source'] == stress.PANEL, 'C18-E sensor identity')
    a = replay.load(scored, pin, 'observed')
    pred = replay.load(scored, pin, 'requests')
    priorities = scores(a, pred)
    first = d.seal(out/'priority.npz', priorities)
    evidence = write(folder, a)
    second = d.seal(out/'evidence.npz', evidence)
    true, gaps, error = truth(folder, a)
    report = summarize(priorities, evidence, true, gaps, a)
    report.update(max_error=error, histories=108, tiles=1944, actions=648)
    third = d.seal(out/'private.npz', dict(true=true, gaps=gaps))
    dump(out/'done.json', dict(panel=stress.PANEL, parent=pin, priority=first,
                               evidence=second, private=third,
                               summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
