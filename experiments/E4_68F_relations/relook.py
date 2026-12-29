"""F3 train, E4.68-F. Replay purchased depth at departure. Never issues permission."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


PIN = 'a02d239cd309140d9d1120d7196e18537b7b3547a11836c84b34219b0789171c'
ORDER = '8ed2ffef422b99c2bc444781fa64a89512279e07f64c64bed3dc87149d6f23bf'
FRAMES = np.array([36, 42, 48])
PATCHES = 30 * 52
FEE = 4
RADIUS = .20
PASS_M = .020
METHODS = ('uniform', 'geometry', 'motion', 'risk_geometry', 'site', 'risk_site',
           'shifted', 'feedback')
SEED = 6804


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def motion_basis(endpoints):
    """Orthogonal basis of the plan plane, with no vertical origin or gravity input."""
    _, s, vh = np.linalg.svd(np.asarray(endpoints, float), full_matrices=False)
    check(s.shape == (3,) and s[1] > 1e-6 and s[2] < 1e-6, 'expected a plane of proposals')
    return vh[:2].T


def swept_distance(points, actions, velocity=None):
    """[D,N] closest in-plane centre distances over the full one-second linear paths."""
    relative = actions[:, None, :] if velocity is None else actions[:, None, :] - velocity[None]
    denom = np.sum(relative**2, -1)
    dot = np.sum(relative * points[None], -1)
    t = np.divide(dot, denom, out=np.zeros_like(dot, dtype=float), where=denom > 0)
    return np.linalg.norm(points[None] - np.clip(t, 0., 1.)[..., None] * relative, axis=-1)


def rays(x, y, k, basis):
    xy1 = np.stack((x, y, np.ones_like(y)), -1)
    return xy1 @ np.linalg.inv(k).T @ basis


def projected(z, ray, actions):
    """Flags identify projected conflicts only. Invalid depth has no point."""
    return (z > 0)[None] & (swept_distance(z[:, None]*ray, actions) < RADIUS-.001)


def response(old, newer):
    """Only the inner 10×10 can have complete 3×3 windows inside a purchased tile."""
    target = old[1:-1, 1:-1]
    windows = np.lib.stride_tricks.sliding_window_view(newer, (3, 3))
    low = windows.min((-2, -1))
    high = windows.max((-2, -1))
    valid = low > 0
    passed = valid & (low > target+PASS_M)
    nearer = valid & (high < target-PASS_M)
    same = valid & (low >= target-PASS_M) & (high <= target+PASS_M)
    return dict(passed=passed, nearer=nearer, similar=same, missing=~valid,
                mixed=valid & ~(passed | nearer | same))


def review(tile, ray, actions):
    """Apply one paid observation to all proposals. No decisions or body pose labels."""
    hits = [projected(z.ravel(), ray.reshape(-1, 2), actions).reshape(-1, 12, 12)
            for z in tile]
    fresh = np.ones((12, 12), bool)
    fresh[6, 6] = False
    counts = {f'extra{frame}': x[:, fresh].sum(1) for frame, x in zip(FRAMES, hits)}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        stem = f'{FRAMES[a]}_{FRAMES[b]}_'
        # Invalid old pixels have no address and hence cannot vote for a refutation.
        prior = hits[a][:, 1:-1, 1:-1]
        for state, mask in response(tile[a], tile[b]).items():
            counts[stem+state] = (prior & mask).sum((1, 2))
        counts[stem+'border'] = hits[a].sum((1, 2)) - prior.sum((1, 2))
    return counts


def priorities(center, ray, actions, risk, site):
    """Only centre depths and departure predictions. No access to the relook reader."""
    old, _, now = center
    point = now[:, None]*ray
    dist = swept_distance(point, actions)
    geometry = np.exp(-.5*(dist/RADIUS)**2) * (now > 0)
    # Apparent axial flow on a fixed ray. It need not follow one material point.
    valid = (old > 0) & (now > 0)
    v = 2.*(now-old)[:, None]*ray
    moving = swept_distance(point, actions, v)
    motion = np.exp(-.5*(moving/RADIUS)**2) * valid
    motion *= 1 + (valid & (abs(now-old) > PASS_M))
    prob = np.exp(site-site.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    weighted = prob*risk[:, None]
    shifted = np.roll(weighted.reshape(-1, 30, 52), 26, axis=2).reshape(prob.shape)
    return dict(geometry=geometry, motion=motion, risk_geometry=geometry*risk[:, None],
                site=prob, risk_site=weighted, shifted=shifted, feedback=weighted)


def choose(method, scores, chosen, seen, uniform):
    """Buy one address. A uniform ticket uses a geometry-only trigger for comparison."""
    priority = scores['geometry' if method == 'uniform' else method]
    covered = priority[:, chosen].max(1) if chosen else np.zeros(len(priority))
    gain = np.maximum(priority - covered[:, None], 0.)
    if method == 'feedback':
        # Diminishing returns only. No conflict or pass ever deletes a candidate.
        gain /= (1+seen[:, None])
    if method == 'uniform':
        patch = uniform[len(chosen)]
    else:
        # Ties favour total support then row-major patch order.
        order = np.lexsort((np.arange(priority.shape[1]), -priority.sum(0), -gain.sum(0)))
        patch = next(int(p) for p in order if p not in chosen)
    trigger = np.lexsort((np.arange(len(priority)), -priority[:, patch], -gain[:, patch]))[0]
    return int(patch), int(trigger)


def purchases(center, k, endpoints, risk, site, buy, uniform):
    """The caller supplies a reader exposing just one named patch per invocation."""
    basis = motion_basis(endpoints)
    actions = endpoints @ basis
    y, x = np.divmod(np.arange(PATCHES), 52)
    ray = rays(12*x+6, 12*y+6, k, basis)
    hints = priorities(center, ray, actions, risk, site)
    initial = np.stack([projected(z, ray, actions).sum(1) for z in center])
    result = {}
    for method in METHODS:
        seen = np.zeros(len(actions), int)
        chosen, records = [], []
        for _ in range(FEE):
            patch, trigger = choose(method, hints, chosen, seen, uniform)
            yy, xx = np.indices((12, 12))
            tile = buy(patch)
            check(np.array_equal(tile[:, 6, 6], center[:, patch]), 'centre was changed')
            directions = rays(12*x[patch]+xx, 12*y[patch]+yy, k, basis)
            counts = review(tile, directions, actions)
            seen += counts['extra48'] > 0
            chosen.append(patch)
            records.append((patch, trigger, counts))
        result[method] = records
    return initial, result


def reader(folder):
    """Physical service. Never fetch a whole depth frame for selection or evaluation."""
    depth, valid = [np.load(folder/sub/'frames.npy', mmap_mode='r', allow_pickle=False)
                    for sub in ('depth', 'valid_mask')]
    check(depth.shape == valid.shape == (49, 360, 624) and valid.dtype == bool, 'depth shape')

    def fetch(y, x):
        idx = (FRAMES[:, None], y[None], x[None])
        z = depth[idx].astype(float)
        check(np.isfinite(z).all() and (z >= 0).all() and np.array_equal(valid[idx], z > 0),
              'invalid depth record')
        return z

    y, x = np.divmod(np.arange(PATCHES), 52)
    center = fetch(12*y+6, 12*x+6)
    dy, dx = np.divmod(np.delete(np.arange(144), 6*12+6), 12)

    def buy(patch):
        check(0 <= patch < PATCHES, 'address')
        tail = fetch(12*y[patch]+dy, 12*x[patch]+dx)
        return np.insert(tail, 6*12+6, center[:, patch], axis=1).reshape(3, 12, 12)

    return center, buy


def requests(root):
    """Trusted dispatch validates metadata. Scoring, body poses and IDs stay out."""
    check(hashlib.sha256((root/'SHA256SUMS').read_bytes()).hexdigest() == PIN, 'edition')
    routes, keys = [], []
    for sample in sorted(root.glob('Sample_*')):
        trajectory = np.load(sample/'actions/trajectories.npy', allow_pickle=False)
        check(trajectory.shape == (34, 13, 4, 4), 'plan shape')
        end = trajectory[:, -1, :3, 3]
        check(np.allclose(trajectory[:, :, :3, 3], end[:, None]*np.linspace(0, 1, 13)[None, :, None],
                          atol=1e-9, rtol=0.), 'nonlinear plan')
        histories = json.loads((sample/'metadata/lineage.json').read_bytes())['histories']
        check(len(histories) == 3, 'history count')
        for row in histories:
            folder = (sample/row['observation_path']).resolve()
            check(folder.parent == (sample/'observations').resolve() and row['family'] == 'F3'
                  and row['split'] == 'train' and row['query_frame'] == 48, 'route')
            c = json.loads((folder/'calibration.json').read_bytes())
            pose = np.asarray(c['camera_cv'])[FRAMES]
            check(np.all(pose == pose[-1]) and np.allclose(pose[-1], np.eye(4), atol=1e-9)
                  and np.allclose(c['t_s'], np.arange(49)/24), 'fixed-camera relook only')
            keys.append(row['history_key'])
            routes.append((folder, np.asarray(c['K_rgb']), end))
    check(len(routes) == 39 and hashlib.sha256('\n'.join(keys).encode()).hexdigest() == ORDER,
          'history order')
    return routes


def csv_write(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(root, predictions):
    with np.load(predictions, allow_pickle=False) as p:
        risk = np.asarray(p['risk'], float)
        site = p['site']
        check(risk.shape == (39, 34) and np.isfinite(risk).all() and ((risk >= 0) & (risk <= 1)).all()
              and site.shape == (39, 34, 5, 30, 52) and np.isfinite(site).all(), 'predictions')
    # Identical random addresses for identical grids. Uniform is one fixed draw.
    uniform = np.random.default_rng(SEED).choice(PATCHES, FEE, replace=False)
    records = []
    for h, (folder, k, end) in enumerate(requests(root)):
        center, buy = reader(folder)
        initial, results = purchases(center, k, end, risk[h], site[h, :, 4].astype(float).reshape(
            34, PATCHES), buy, uniform)
        for method, tickets in results.items():
            for rank, (patch, trigger, counts) in enumerate(tickets, 1):
                for d in range(34):
                    row = dict(h=h, d=d, method=method, rank=rank, patch=patch, trigger=trigger)
                    row.update({f'center{t}': int(n[d]) for t, n in zip(FRAMES, initial)})
                    row.update({key: int(value[d]) for key, value in counts.items()})
                    records.append(row)
    return records


def annotations(target):
    """Scorer only. Track the sparse reference on and off the centre grid separately."""
    tables = {}
    for name in ('source', 'static', 'future'):
        for suffix in ('center', 'noncenter'):
            edges = target[name+'_'+suffix]
            h, d, t, p = edges[:, :4].T
            valid = np.isin(t, FRAMES)
            for field, mask in (('sync', edges[:, 4] == 1), ('local_clear', edges[:, 4] == 0)) \
                    if name == 'future' else ((name, valid),):
                keep = valid & mask
                table = np.zeros((39, 34, PATCHES), bool)
                table[h[keep], d[keep], p[keep]] = True
                tables.setdefault(field, {})[suffix] = table
    return tables


def score_action(tickets, tables):
    """Trigger-only and all-action lookup use the exact same paid ticket sequence."""
    first = tickets[0]
    h, d = first['h'], first['d']
    ids = [r['patch'] for r in tickets]
    own = [r['patch'] for r in tickets if r['trigger'] == d]
    check(len(set(ids)) == FEE and len(ids) == FEE, 'purchase budget')
    result = {}
    for name, table in tables.items():
        base = bool(table['center'][h, d].any())
        extra = table['noncenter'][h, d]
        result.update({name+'_center': base, name+'_eligible': bool(extra.any()),
                       name+'_trigger': bool(extra[own].any()), name+'_shared': bool(extra[ids].any()),
                       name+'_added': not base and bool(extra[ids].any())})
    for t in FRAMES:
        existed = first[f'center{t}'] > 0
        fresh = any(r[f'extra{t}'] for r in tickets)
        result.update({f'projected{t}_center': existed, f'projected{t}_paid': fresh,
                       f'projected{t}_added': fresh and not existed})
    for a, b in ((36, 42), (36, 48), (42, 48)):
        for key in ('passed', 'nearer', 'similar', 'mixed', 'missing', 'border'):
            col = f'{a}_{b}_{key}'
            result[col] = any(r[col] for r in tickets)
    result['refuted'] = result['36_48_passed'] or result['42_48_passed']
    result['refuted_with_current'] = result['refuted'] and result['projected48_paid']
    result['refuted_with_sync'] = result['refuted'] and result['sync_shared']
    result['clear_with_sync'] = result['local_clear_shared'] and result['sync_shared']
    result['loss_of_projected_hit'] = result['projected36_paid'] and not result['projected48_paid']
    result['gain_of_projected_hit'] = not result['projected36_paid'] and result['projected48_paid']
    return {key: int(value) for key, value in result.items()}


def evaluate(records, target):
    y, contact = target['y'], target['contact']
    check(y.shape == contact.shape == (39, 34) and y.sum() == 345 and contact.sum() == 4
          and not np.any(y & contact), 'F3 scoring roster')
    flip = (y.reshape(13, 3, 34).max(1) != y.reshape(13, 3, 34).min(1)).repeat(3, 0)
    tables = annotations(target)
    groups = {}
    for r in records:
        groups.setdefault((r['method'], r['h'], r['d']), []).append(r)
    rows, summary = [], {}
    for (method, h, d), tickets in groups.items():
        label = 'BLOCK' if y[h, d] else ('CONTACT' if contact[h, d] else 'FREE')
        flags = score_action(tickets, tables)
        rows.append(dict(method=method, h=h, d=d, label=label, flip=int(flip[h, d]), **flags))
        for group in ('all', label, *(['flip_'+label] if flip[h, d] else [])):
            bucket = summary.setdefault(method, {}).setdefault(group, dict(n=0))
            bucket['n'] += 1
            for name, count in flags.items():
                bucket[name] = bucket.get(name, 0)+count
    check(len(rows) == len(METHODS)*1326 and all(summary[m]['all']['n'] == 1326
          for m in METHODS), 'incomplete actions')
    return rows, summary


def main(root, predictions, targets, out):
    out.mkdir(parents=True, exist_ok=True)
    records = replay(root, predictions)
    csv_write(out/'relook_reads.csv', records)
    # All selections, reweighting and feedback are fixed before targets are opened.
    with np.load(targets, allow_pickle=False) as private:
        actions, summary = evaluate(records, private)
    csv_write(out/'relook_actions.csv', actions)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (predictions, targets, out/'relook_reads.csv', out/'relook_actions.csv')}
    result = dict(pin=PIN, order=ORDER, seed=SEED, sha256=hashes, per_method=dict(
        tickets=39*FEE, extra_depth=39*FEE*3*143, action_matches=39*FEE*34),
        methods=summary, scope='training-set coverage only, no permissions or executed actions')
    with (out/'done.json').open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
