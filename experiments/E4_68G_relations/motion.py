"""Frozen G scores, same paid tickets. Apparent axial velocity is not material motion."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as f
from experiments.E4_68F_relations.score import comparisons, digest
from .feedback import seal

METHODS = ('geometry', 'risk_site', 'update')
SEEDS = ('6801', '6802', '6803', 'mean')
PUBLIC = '4c92345ce3c101508e6085e6be28bfb63a9804305a0b9b7d8713101de2fe02bb'
TARGET = '435769cb5f77ea1b8788a00dbb408ec5f95a7aa72ef9906432ceaf7af058e333'
LIMIT = f.RADIUS - .001


def simultaneous(x, u, v, actions):
    """Per action and ray, minimize the larger distance at ONE common time in [0,1]."""
    b = u[None] - actions[:, None]
    c = v[None] - actions[:, None]
    bb, cc = (b*b).sum(-1), (c*c).sum(-1)
    bx, cx = (b*x).sum(-1), (c*x).sum(-1)

    def ratio(num, den):
        return np.divide(num, den, out=np.zeros_like(num), where=den != 0).clip(0., 1.)

    # Both quadratics share the value at t=0. Parallel or constant cases
    # have no extra isolated vertex/root, and t=0 is already included.
    best = np.broadcast_to((x*x).sum(-1), bb.shape).copy()
    for t in (np.ones_like(bb), ratio(-bx, bb), ratio(-cx, cc), ratio(2*(cx-bx), bb-cc)):
        q = x + t[..., None]*b
        r = x + t[..., None]*c
        np.minimum(best, np.maximum((q*q).sum(-1), (r*r).sum(-1)), out=best)
    return np.sqrt(best)


def distances(z, rays, actions):
    """Static, forward and reversed per-ray distances. Infinity marks no observation."""
    result = np.full((3, len(actions), len(rays)), np.inf)
    present = z[2] > 0
    result[0][:, present] = f.swept_distance(z[2, present, None]*rays[present], actions)
    valid = (z > 0).all(0)
    x = z[2, valid, None]*rays[valid]
    u, v = 4*np.diff(z[:, valid], axis=0)[..., None]*rays[valid]
    for i, sign in enumerate((1, -1), 1):
        result[i][:, valid] = simultaneous(x, sign*u, sign*v, actions)
    return result


def paid(patches, buy, center, k, basis, actions):
    """A refutation is local to one old projected ray of one action, including centres."""
    y, x = np.divmod(patches[:, None, None], 52)
    yy, xx = np.indices((12, 12))
    rays = f.rays(x*12+xx, y*12+yy, k, basis)
    tiles = np.stack([buy(int(p)) for p in patches], axis=1)
    f.check(np.array_equal(tiles[:, :, 6, 6], center[:, patches]), 'paid centres')
    old_pass = np.zeros((len(actions), len(patches), 12, 12), bool)
    for t in (0, 1):
        for j, tile in enumerate(tiles.transpose(1, 0, 2, 3)):
            passed = f.response(tile[t], tile[2])['passed']
            old = tile[t, 1:-1, 1:-1].ravel()
            hit = f.projected(old, rays[j, 1:-1, 1:-1].reshape(-1, 2), actions)
            old_pass[:, j, 1:-1, 1:-1] |= passed & hit.reshape(len(actions), 10, 10)
    extra = np.ones((12, 12), bool)
    extra[6, 6] = False
    d = distances(tiles[:, :, extra].reshape(3, -1), rays[:, extra].reshape(-1, 2), actions)
    excluded = np.zeros((len(actions), f.PATCHES), bool)
    excluded[:, patches] = old_pass[:, :, 6, 6]
    return d, np.concatenate((excluded, old_pass[:, :, extra].reshape(len(actions), -1)), 1)


def reduce_rays(d, refuted):
    """The static channel remains intact. Separately audit support on other rays."""
    base, forward, reverse = d.min(-1)
    f.check(np.isfinite(base).all(), 'no valid current centre')
    other = np.where(refuted, np.inf, d[:2]).min(-1)
    return dict(static=base, forward=np.minimum(base, forward), reverse=np.minimum(base, reverse),
                triplets=np.isfinite(d[1, 0]).sum(), refuted=refuted.any(-1),
                other_static=other[0] < LIMIT, other_motion=other[1] < LIMIT,
                other_forward=np.minimum(base, other[1]))


def ticket_ids(path):
    ids = {m: np.full((39, f.FEE, 34), -1, int) for m in METHODS}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            method = row['method']
            if method not in ids:
                continue
            h, rank, d, p = (int(row[key]) for key in ('h', 'rank', 'd', 'patch'))
            f.check(0 <= h < 39 and 1 <= rank <= f.FEE and 0 <= d < 34 and 0 <= p < f.PATCHES
                    and ids[method][h, rank-1, d] == -1, 'ticket indices')
            ids[method][h, rank-1, d] = p
    for method, grid in ids.items():
        pick = grid[:, :, 0]
        f.check((grid == pick[..., None]).all() and (pick >= 0).all()
                and (np.diff(np.sort(pick), axis=1) > 0).all(), 'incomplete or unshared tickets')
        ids[method] = pick
    f.check(np.array_equal(ids['geometry'], np.repeat(ids['geometry'][::3], 3, 0)),
            'geometry must be identical within parent')
    return ids


def observe(root, public, ids):
    rows = []
    with np.load(public, allow_pickle=False) as data:
        bank, kin = data['action'], data['k']
        z = data['z'][:, f.FRAMES].reshape(39, 3, -1)
    y, x = np.divmod(np.arange(f.PATCHES), 52)
    for h, (folder, k, end) in enumerate(f.requests(root)):
        center, buy = f.reader(folder)
        f.check(np.array_equal(center, z[h]) and np.array_equal(k, kin[h])
                and np.allclose(end, bank[h], atol=1e-9, rtol=0.), 'F centre, intrinsic or action')
        basis = f.motion_basis(bank[h])
        actions = bank[h] @ basis
        c = distances(center, f.rays(12*x+6, 12*y+6, k, basis), actions)
        record = {'center': reduce_rays(c, np.zeros_like(c[0], bool))}
        for m in METHODS:
            extra, old = paid(ids[m][h], buy, center, k, basis, actions)
            record[m] = reduce_rays(np.concatenate((c, extra), -1), old)
        rows.append(record)
    series = {m: {k: np.stack([r[m][k] for r in rows]) for k in rows[0][m]} for m in rows[0]}
    for key in ('center', 'geometry'):
        d = series[key]['static']
        f.check(np.array_equal(d, np.repeat(d[::3], 3, 0)), 'same-frame static distances')
    return bank, series


def ensemble(p):
    # G saves its probability average in FP32, after averaging individual seeds in FP64.
    return np.concatenate((p, p.mean(0, keepdims=True).astype(np.float32)))


def corrected(p, gain):
    """Preserve predictions exactly when the prior does not change."""
    f.check((gain >= 0).all() and np.isfinite(gain).all(), 'nonnegative prior increment')
    updated = p / (p + (1.-p)*np.exp(-gain))
    return ensemble(np.where(gain > 0, updated, p))


def predict(seeds, series):
    raw = series['center']['static']
    result = dict(raw=ensemble(seeds))
    for m, values in series.items():
        for arm in ('static', 'forward', 'reverse', 'other_forward'):
            if m == 'center' and arm in ('static', 'other_forward'):
                continue
            gain = (raw-values[arm])/f.RADIUS
            result[m+'_'+arm] = corrected(seeds, gain)
            if arm == 'forward':
                result[m+'_mean'] = corrected(seeds, gain.mean(1, keepdims=True))
    return result


def changes(before, after, classes):
    """Paired counts retain both directions, even where monotonicity implies zero losses."""
    low, high = before < .5, after >= .5
    return {k: dict(n=int(mask.sum()), low=int((mask & low).sum()),
                    gained=int((mask & low & high).sum()), lost=int((mask & ~low & ~high).sum()),
                    alerted=int((mask & high).sum())) for k, mask in classes.items()}


def measure(bank, y, contact, classes, raw, p):
    pairs = comparisons(bank, y, contact, p)
    err = (p-y)**2
    return dict(brier=float(err.mean()), parent_brier=err.reshape(13, -1).mean(1).tolist(),
                vs_raw=changes(raw, p, classes), swap=pairs['swap'], alt=pairs['alt'],
                did_logit=pairs['logit']['did'])


def differences(raw, center, static, forward, y, classes):
    """(Paid forward - paid static) - (centre forward - centre static)."""
    def contrast(fn):
        return (fn(forward)-fn(static)) - (fn(center)-fn(raw))

    delta = contrast(lambda p: (p-y)**2)
    warning = contrast(lambda p: (p >= .5).astype(int))
    return dict(brier=float(delta.mean()), parent_brier=delta.reshape(len(y)//3, -1).mean(1).tolist(),
                probability=float(contrast(lambda p: p).mean()),
                alerts={k: int(warning[v].sum()) for k, v in classes.items()})


def assess(target, bank, ids, series, prob):
    with np.load(target, allow_pickle=False) as labels:
        y, contact = labels['y'], labels['contact']
        tables = f.annotations(labels)
    f.check(y.shape == contact.shape == (39, 34) and y.sum() == 345 and contact.sum() == 4
            and not (y & contact).any(), 'physical roster')
    classes = dict(BLOCK=y, FREE=~y & ~contact, CONTACT=contact)
    support = {m: {k: np.take_along_axis(tables[k]['noncenter'], ids[m][:, None], 2).any(2)
                   for k in ('sync', 'source', 'static')} for m in METHODS}
    report = {}
    for index, seed in enumerate(SEEDS):
        p = {name: a[index] for name, a in prob.items()}
        raw = p['raw']
        scores = {key: measure(bank, y, contact, classes, raw, value) for key, value in p.items()}
        methods = {}
        for m in METHODS:
            values = series[m]
            refuted = values['refuted']
            other = values['other_static'] | values['other_motion']
            after = p[m+'_forward']
            same = dict(center='center_forward', static=m+'_static', reverse=m+'_reverse',
                        mean=m+'_mean', other=m+'_other_forward', geometry='geometry_forward')
            contrasts = {key: changes(p[name], after, classes) for key, name in same.items()}
            detail = dict(refuted=refuted, refuted_other=refuted & other,
                          refuted_motion_only=refuted & values['other_motion'] & ~values['other_static'],
                          refuted_sync=refuted & support[m]['sync'], **support[m])
            strata = {k: changes(raw, after, {label: mask & v for label, mask in classes.items()})
                      for k, v in detail.items()}
            effect = differences(raw, p['center_forward'], p[m+'_static'], after, y, classes)
            methods[m] = dict(vs=contrasts, subsets=strata, paid_motion_difference=effect)
        report[seed] = dict(scores=scores, methods=methods)
    links = {m+'_'+k: value for m, table in support.items() for k, value in table.items()}
    return report, dict(block=y, contact=contact, **links)


def frozen(model, mode, replay):
    info = json.loads((model/'done.json').read_bytes())
    proof = json.loads((replay/'done.json').read_bytes())
    f.check(mode in info['modes'] and mode != 'noprior' and info['public'] == PUBLIC
            and info['target'] == proof['targets'] == TARGET and info['replies'] == proof['replies']
            and proof['pin'] == f.PIN and proof['order'] == f.ORDER, 'training or replay edition')
    scores, files = [], {}
    for seed in SEEDS:
        filename = mode + ('' if seed == 'mean' else '_'+seed) + '.npz'
        path = model/filename
        files[filename] = digest(path)
        f.check(files[filename] == info['files'][filename], 'OOF digest')
        with np.load(path, allow_pickle=False) as data:
            scores.append(data['risk'].astype(float))
    p = np.stack(scores)
    f.check(p.shape == (4, 39, 34) and ((p > 0) & (p < 1)).all()
            and np.array_equal(ensemble(p[:3]), p) and proof['predictions'] == files[mode+'.npz'],
            'OOF risks, mean or replay')
    files['tickets.csv'] = digest(replay/'tickets.csv')
    f.check(files['tickets.csv'] == proof['files']['tickets.csv'], 'unsealed tickets')
    return p[:3], ticket_ids(replay/'tickets.csv'), files


def main(root, public, target, model, mode, replay, out):
    out.mkdir(parents=True, exist_ok=True)
    f.check(digest(public) == PUBLIC, 'public input')
    scores, ids, files = frozen(model, mode, replay)
    bank, series = observe(root, public, ids)
    prob = predict(scores, series)
    private = {'risk_'+k: v for k, v in prob.items()}
    private.update({'tickets_'+k: v for k, v in ids.items()})
    private.update({m+'_'+k: v for m, row in series.items() for k, v in row.items()})
    with (out/'actions.npz').open('xb') as stream:
        np.savez(stream, **private)
    # Freeze all scores before loading candidate labels or physical support.
    f.check(digest(target) == TARGET, 'scoring target')
    report, scored = assess(target, bank, ids, series, prob)
    with (out/'scored.npz').open('xb') as stream:
        np.savez(stream, **scored)
    units = {m: dict(triplets=int(r['triplets'].sum()),
                     no_triplet_histories=int((r['triplets'] == 0).sum())) for m, r in series.items()}
    seal(out, mode=mode, public=PUBLIC, target=TARGET, inputs=files, actions=digest(out/'actions.npz'),
         scored=digest(out/'scored.npz'), scope='F3 train. Offline projected motion warnings only',
         per_paid_method=dict(
             tickets=39*f.FEE, extra_depth=39*f.FEE*143*3), units=units, seeds=report)


if __name__ == '__main__':
    root, public, target, model, mode, replay, out = sys.argv[1:]
    main(Path(root), Path(public), Path(target), Path(model), mode, Path(replay), Path(out))
