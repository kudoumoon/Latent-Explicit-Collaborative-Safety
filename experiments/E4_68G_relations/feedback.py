"""E4.68-G F3 train. Offline depth supervision and four-ticket departure replay."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as f
from experiments.E4_68F_relations import retain

CHANNELS = ('hit', 'refute', 'gap', 'residual')
SHAPE = (39, 34, f.PATCHES)


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for piece in iter(lambda: stream.read(2**20), b''):
            h.update(piece)
    return h.hexdigest()


def seal(out, **fields):
    with (out/'done.json').open('x') as fp:
        json.dump(dict(pin=f.PIN, order=f.ORDER, **fields), fp, indent=2, allow_nan=False)


def flags(tile, counts):
    """Observable flags for one F.review receipt. Border and missing can overlap."""
    missing = (tile[2] == 0).any() | ((counts['36_48_missing'] + counts['42_48_missing']) > 0)
    border = (counts['36_48_border'] + counts['42_48_border']) > 0
    return dict(hit=counts['extra48'] > 0,
                refute=(counts['36_48_passed'] + counts['42_48_passed']) > 0,
                gap=missing | border, missing=missing, border=border)


def bulk(tiles, ray, actions):
    """Three frames × N tiles. Equivalent to flags(tile, F.review(...)) per tile."""
    def conflicts(z):
        # Same component order and float64 intermediates as F.swept_distance.
        x, y = (z.reshape(-1, 1) * ray.reshape(-1, 2)).T
        u, v = actions.T[:, :, None]
        denom = u*u + v*v
        dot = u*x + v*y
        t = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)
        np.clip(t, 0., 1., out=t)
        dist = np.sqrt((x - t*u)**2 + (y - t*v)**2)
        return (dist.reshape(len(actions), *z.shape) < f.RADIUS-.001) & (z > 0)

    now = tiles[-1]
    current = conflicts(now)
    center = current[:, :, 6, 6].copy()
    current[:, :, 6, 6] = False
    hit = current.any((2, 3))
    low = np.lib.stride_tricks.sliding_window_view(now, (3, 3), axis=(1, 2)).min((-2, -1))
    missing = np.broadcast_to((now == 0).any((1, 2)), hit.shape).copy()
    border = np.zeros_like(hit)
    refute = np.zeros_like(hit)
    for old in tiles[:-1]:
        prior = conflicts(old)
        inner = prior[:, :, 1:-1, 1:-1]
        refute |= (inner & (low > old[:, 1:-1, 1:-1] + f.PASS_M)).any((2, 3))
        missing |= (inner & (low <= 0)).any((2, 3))
        border |= prior.sum((2, 3)) > inner.sum((2, 3))
    return dict(hit=hit, refute=refute, gap=missing | border, missing=missing, border=border,
                center=center)


def build(root, out):
    """Private supervision bank. No dispatch labels or scoring files required."""
    out.mkdir(parents=True, exist_ok=True)
    data = {k: np.empty(SHAPE, bool) for k in ('hit', 'refute', 'gap', 'missing', 'border')}
    data['center'] = np.zeros(SHAPE[:2], bool)
    yy, xx = np.indices((12, 12))
    for h, (folder, k, end) in enumerate(f.requests(root)):
        basis = f.motion_basis(end)
        actions = end @ basis
        center, buy = f.reader(folder)
        for start in range(0, f.PATCHES, 52):
            p = np.arange(start, start+52)
            y, x = np.divmod(p[:, None, None], 52)
            ray = f.rays(12*x+xx, 12*y+yy, k, basis)
            tiles = np.stack([buy(i) for i in p], axis=1)
            batch = bulk(tiles, ray, actions)
            data['center'][h] |= batch.pop('center').any(1)
            for name, values in batch.items():
                data[name][h][:, p] = values
            # Cross-check a rotating address in each row with the unmodified scalar service.
            i = (h + start//52) % 52
            tile = tiles[:, i]
            actual = flags(tile, f.review(tile, ray[i], actions))
            f.check(all(np.array_equal(batch[n][:, i], v) for n, v in actual.items()),
                    'bulk response mismatch')
        y, x = np.divmod(np.arange(f.PATCHES), 52)
        ray = f.rays(12*x+6, 12*y+6, k, basis)
        f.check(np.array_equal(data['center'][h], f.projected(center[-1], ray, actions).any(1)),
                'center mismatch')
        print('offline history', h, flush=True)
    path = out/'replies.npz'
    with path.open('xb') as fp:
        np.savez(fp, **data)
    seal(out, replies=digest(path), shape=SHAPE, centers=39*34, checked_tiles=39*30,
         offline_extra_depth=39*f.PATCHES*3*143,
         counts={key: int(v.sum()) for key, v in data.items()})


def targets(data, ids, y):
    hit, refute, gap, center = (data[n][ids] for n in ('hit', 'refute', 'gap', 'center'))
    f.check(y.shape == center.shape == hit.shape[:2] and y.dtype == bool, 'binary risk labels')
    residual = (y & ~center)[..., None] & ~hit
    return np.stack((hit, refute, gap, residual), axis=-1)


def supervision(path, train, y):
    """Construct targets only for the designated training histories, in caller order."""
    ids = np.asarray(train)
    f.check(ids.ndim == 1 and ids.dtype.kind in 'iu' and len(np.unique(ids)) == len(ids)
            and (ids >= 0).all() and (ids < 39).all(), 'history indices')
    with np.load(path, allow_pickle=False) as data:
        return targets(data, ids, y)


METHODS = ('geometry', 'risk_site', 'point', 'fixed', 'update')


def pick(response, chosen, covered):
    """Marginal support for first projected conflict and first refutation, separately."""
    previous = response[:, chosen].max(1) if chosen else np.zeros_like(response[:, 0])
    gain = np.maximum(response-previous[:, None, :], 0.)
    gain *= ~covered[:, None, :]
    totals = gain.sum((0, 2))
    raw = response.sum((0, 2))
    order = np.lexsort((np.arange(len(raw)), -raw, -totals))
    p = next(int(i) for i in order if i not in chosen)
    trigger = np.lexsort((np.arange(len(response)), -response[:, p].sum(1),
                          -gain[:, p].sum(1)))[0]
    return p, int(trigger), float(totals[p])


def history(h, center, k, end, buy, risk, site, point, reply):
    """Only the callback can reveal a paid tile. No access to the offline target bank."""
    basis = f.motion_basis(end)
    actions = end @ basis
    y, x = np.divmod(np.arange(f.PATCHES), 52)
    yy, xx = np.indices((12, 12))
    ray = f.rays(12*x+6, 12*y+6, k, basis)
    initial = {f'center{t}': f.projected(z, ray, actions).sum(1)
               for t, z in zip(f.FRAMES, center)}
    base = f.priorities(center, ray, actions, risk, site)
    base['point'] = point
    records, saved = [], []
    for method in METHODS:
        chosen = []
        covered = np.zeros((len(actions), 2), bool)
        covered[:, 0] = initial['center48'] > 0
        observed = []
        for j in range(f.FEE):
            if method in ('fixed', 'update') and j:
                patch, trigger, gain = pick(reply[..., :2], chosen, covered)
            else:
                strategy = 'geometry' if method in ('fixed', 'update') else method
                patch, trigger = f.choose(strategy, base, chosen, None, None)
                gain = None
            tile = buy(patch)
            f.check(np.array_equal(tile[:, 6, 6], center[:, patch]), 'center changed')
            directions = f.rays(12*x[patch]+xx, 12*y[patch]+yy, k, basis)
            counts = f.review(tile, directions, actions)
            result = flags(tile, counts)
            for d in range(len(actions)):
                fields = {key: int(v[d]) for key, v in {**initial, **counts, **result}.items()}
                records.append(dict(method=method, h=h, d=d, rank=j+1, patch=patch, trigger=trigger,
                                    low=int(risk[d] < .5), gain=gain,
                                    covered_hit=int(covered[d, 0]), covered_refute=int(covered[d, 1]),
                                    **fields))
            seen = np.stack([result['hit'], result['refute']], -1)
            if method == 'update':
                covered |= seen
            chosen.append(patch)
            observed.append(seen)
        hit, refute = np.stack(observed).transpose(2, 0, 1)
        kept = retain.select(point[:, chosen].T, hit, refute)
        forecast = reply[:, chosen, :2].transpose(1, 0, 2)
        kept['forecast'] = max(retain.PAIRS, key=lambda pair: forecast[list(pair)].max(0).sum())
        for policy, (i, j) in kept.items():
            saved.append(dict(method=method, h=h, keep=policy, a=chosen[i], b=chosen[j]))
    return records, saved


def predictions(path):
    def probability(x):
        return np.exp(-np.logaddexp(0., -x))

    with np.load(path, allow_pickle=False) as data:
        risk, site, point, reply = (data[n].astype(float) for n in ('risk', 'site', 'point', 'reply'))
    f.check(all(np.isfinite(x).all() for x in (risk, site, point, reply))
            and risk.shape == SHAPE[:2] and ((risk >= 0) & (risk <= 1)).all()
            and reply.shape == (*SHAPE, 4), 'invalid predictions')
    return (risk, site.reshape(39, 34, 5, -1)[:, :, -1].reshape(SHAPE),
            probability(point.reshape(SHAPE)), probability(reply))


def errors(truth, pred):
    f.check(truth.shape == pred.shape, 'score shapes')
    return dict(n=truth.size, positive=int(truth.sum()), mean=float(pred.mean()),
                brier=float(np.mean((pred-truth)**2)),
                tp=int((truth & (pred >= .5)).sum()), fp=int((~truth & (pred >= .5)).sum()))


def quality(truth, reply, center, risk):
    """OOF training-fold frequency control. Each parent contributes the same #cells."""
    result = {}
    for i, field in enumerate(CHANNELS):
        y, p = truth[..., i], reply[..., i]
        freq = np.empty_like(p)
        for fold in range(4):
            val = np.arange(39)//3 % 4 == fold
            freq[val] = y[~val].mean()
        result[field] = dict(**errors(y, p), frequency_brier=float(((y-freq)**2).mean()),
                             parent_brier=((y-p)**2).reshape(13, -1).mean(1).tolist())
    simple = (risk * ~center)[..., None] * (1.-reply[..., 0])
    result['factorized'] = errors(truth[..., 3], simple)
    return result


def evaluate(rows, saved, targets_file, replies_file, risk, reply, out):
    with np.load(targets_file, allow_pickle=False) as labels:
        y, contact = labels['y'], labels['contact']
        f.check(y.shape == contact.shape == SHAPE[:2] and y.sum() == 345 and contact.sum() == 4
                and not (y & contact).any(), 'roster')
        tables = f.annotations(labels)
    with np.load(replies_file, allow_pickle=False) as data:
        center = data['center']
        truth = targets(data, np.arange(39), y)
        missing, border = data['missing'], data['border']
    quality_report = quality(truth, reply, center, risk)
    quality_report['gap_breakdown'] = dict(missing=int(missing.sum()), border=int(border.sum()),
                                          both=int((missing & border).sum()))
    all_rows = []
    methods, groups, paired, selections = {}, {}, {}, {}
    for method in METHODS:
        seq = [r for r in rows if r['method'] == method]
        f.check([(r['h'], r['rank'], r['d']) for r in seq] ==
                [(h, j+1, d) for h, j, d in np.ndindex(39, 4, 34)], 'receipt order')
        ids = np.array([r['patch'] for r in seq]).reshape(39, 4, 34)
        f.check((ids == ids[:, :, :1]).all(), 'shared ticket')
        selections[method] = ids[:, :, 0]
        for r in seq:
            h, d, p = r['h'], r['d'], r['patch']
            f.check((r['center48'] > 0) == center[h, d] and r['missing'] == missing[h, d, p]
                    and r['border'] == border[h, d, p] and all(
                        r[n] == truth[h, d, p, i] for i, n in enumerate(CHANNELS[:3])),
                    'online receipt disagrees with supervision')
        result = []
        for h, d in np.ndindex(39, 34):
            tickets = seq[h*136+d:(h+1)*136:34]
            flags_for_action = f.score_action(tickets, tables)
            hit = flags_for_action['projected48_paid']
            refute = flags_for_action['refuted']
            result.append(dict(method=method, h=h, d=d, block=int(y[h, d]), contact=int(contact[h, d]),
                               low=int(risk[h, d] < .5), gap=int(any(t['gap'] for t in tickets)),
                               residual=int(y[h, d] and not (center[h, d] or hit)),
                               refuted_block=int(y[h, d] and refute), **flags_for_action))
        all_rows.extend(result)
        fields = {key: np.array([r[key] for r in result], bool).reshape(39, 34)
                  for key in result[0] if key not in ('h', 'd', 'method')}
        groups[method] = fields
        counts = {}
        for name, mask in [('all', np.ones_like(y)), ('BLOCK', y), ('FREE', ~y & ~contact),
                           ('CONTACT', contact), ('low_block', y & (risk < .5))]:
            counts[name] = dict(n=int(mask.sum()), **{k: int(v[mask].sum()) for k, v in fields.items()})
        retention = {}
        for policy in sorted({r['keep'] for r in saved}):
            keep = [r for r in saved if r['method'] == method and r['keep'] == policy]
            f.check([r['h'] for r in keep] == list(range(39)), 'retention')
            pair = np.array([[r['a'], r['b']] for r in keep])
            f.check((pair[:, 0] != pair[:, 1]).all() and
                    (pair[..., None] == ids[:, None, :, 0]).any(-1).all(), 'unpaid memory')
            for name in ('sync', 'source', 'static'):
                paid = fields[name+'_shared'] & y
                retained = np.take_along_axis(tables[name]['noncenter'], pair[:, None], 2).any(2) & y
                f.check(not (retained & ~paid).any(), 'retained more than purchased')
                retention.setdefault(policy, {})[name] = dict(
                    hit=int(retained.sum()), lost=int((paid & ~retained).sum()),
                    lost_beyond_centers=int((paid & ~retained & ~fields[name+'_center']).sum()))
        counts['retention'] = retention
        methods[method] = counts
    f.csv_write(out/'actions.csv', all_rows)
    updated = selections['update']
    for method, before in selections.items():
        if method in ('fixed', 'geometry'):
            f.check((before[:, 0] == updated[:, 0]).all(), 'common first ticket')
        diff = (np.sort(before, 1) != np.sort(updated, 1)).any(1)
        counts = dict(order_changed=int((before != updated).any(1).sum()),
                      sets_changed=int(diff.sum()))
        for name in ('sync_shared', 'source_added', 'static_added', 'projected48_added', 'refuted'):
            prior = groups[method][name] & y
            after = groups['update'][name] & y
            gain, loss = after & ~prior, prior & ~after
            counts[name] = dict(gain=int(gain.sum()), loss=int(loss.sum()),
                                by_parent=(gain.astype(int)-loss).reshape(13, -1).sum(1).tolist())
        paired[method] = counts
    return dict(quality=quality_report, methods=methods, update_vs=paired)


def replay(root, pred, labels, bank, out):
    out.mkdir(parents=True, exist_ok=True)
    risk, site, point, reply = predictions(pred)
    rows, saved = [], []
    for h, (folder, k, end) in enumerate(f.requests(root)):
        center, buy = f.reader(folder)
        tickets, kept = history(h, center, k, end, buy, risk[h], site[h], point[h], reply[h])
        rows.extend(tickets)
        saved.extend(kept)
    f.csv_write(out/'tickets.csv', rows)
    f.csv_write(out/'kept.csv', saved)
    # No target access until both policies and all storage decisions are on disk.
    hashes = {name: digest(out/name) for name in ('tickets.csv', 'kept.csv')}
    results = evaluate(rows, saved, labels, bank, risk, reply, out)
    hashes['actions.csv'] = digest(out/'actions.csv')
    seal(out, **results, files=hashes, predictions=digest(pred), targets=digest(labels),
         replies=digest(bank), per_method=dict(tickets=156, extra_depth=66924, retained=78),
         scope='F3 train departure coverage only')


if __name__ == '__main__':
    {'build': build, 'replay': replay}[sys.argv[1]](*map(Path, sys.argv[2:]))
