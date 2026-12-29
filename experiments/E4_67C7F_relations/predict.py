"""C7-F. Predict a multi-action physical response code for each historical source."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.geometry import addresses
from experiments.E4_67C2_local.run import check, read, sha, shift
from experiments.E4_67C3_views.model import inputs, GEOM, FEATURES
from experiments.E4_67C4_safety.head import HELD
from experiments.E4_67C7B_residual.predict import index, save, USE
from experiments.E4_67C7F_relations.direct import direct

BASE = ('relation', 'direct', 'no_edge', 'self', 'concat', 'B15', 'B33',
        'geometry', 'slot', 'mean_only')
SWAPS = ('wrong_edge', 'wrong_layer')
METHODS = BASE + SWAPS + ('action_only', 'field_only')


def training_moves(moves):
    norm = np.linalg.norm(moves, axis=1)
    unit = np.divide(moves, norm[:, None], where=norm[:, None] > 0, out=np.zeros_like(moves))
    chosen = (np.arange(34) >= 2) & ((unit @ unit[list(HELD)].T).max(1) < np.cos(np.pi/180))
    check(not chosen[list(HELD)].any() and chosen.any(), 'HELD exclusions')
    return chosen


def targets(q, y):
    """All rows in a source share a latent code, including conflicting queries."""
    check(q.ndim == 3 and q.shape[:2] == y.shape and (q >= 0).all(), 'responses')
    check(not y[~q.any(2)].any(), 'off mask')
    t = np.zeros((len(y), q.shape[2]))
    pos = y.any(1)
    a = q[pos]
    coef = np.linalg.solve(a @ a.transpose(0, 2, 1)+.1*np.eye(q.shape[1]), y[pos, :, None])
    t[pos] = np.einsum('nad,na->nd', a, coef[:, :, 0])
    err = np.einsum('nad,nd->na', q, t)-y
    return t, dict(sse=float((err**2).sum()), hits=int(y.sum()), legal=int(q.any(2).sum()),
                   rank=dict(Counter(map(int, np.linalg.matrix_rank(q)))))


def links(g, poses, k):
    """Project nominal rays, never observed depths. -1 indicates no edge."""
    n = len(poses)
    check(len(g) == n*390 and n >= 2, 'slots')
    s = np.arange(len(g))//390
    target = (s+n//2) % n
    r = poses[target, :3, :3]
    xyz = poses[s, None, :3, 3]+g[:, None, :3]*np.array([.5, 2.])[None, :, None]
    cam = (xyz-poses[target, None, :3, 3]) @ r
    good = cam[:, :, 2] > 1e-7
    uv = cam[:, :, :2]/np.where(good, cam[:, :, 2], 1.)[:, :, None]
    ij = np.floor((uv*k.diagonal()[:2]+k[:2, 2]+.5)/32).astype(int)
    good &= ((ij >= 0) & (ij < [26, 15])).all(2)
    return np.where(good, target[:, None]*390+ij[:, :, 1]*26+ij[:, :, 0], -1)


def neighbor(x, edges):
    valid = edges >= 0
    v = np.where(valid[:, :, None], x[np.maximum(edges, 0)], 0.)
    return v.sum(1)/np.maximum(1, valid.sum(1, keepdims=True))


def panel(geom, gi, i, train):
    obs = read(geom, i+'.npz', gi[i]['sha'])
    check(('target' in obs) == train, 'split')
    moves = obs['moves']
    q, g = addresses(obs['K'], obs['poses'], moves)
    check(np.array_equal(q.any((1, 2)), USE), 'sweep coverage')
    d = dict(q=q, g=g, edge=links(g, obs['poses'], obs['K']),
             moves=moves, group=gi[i]['group'])
    if train:
        y = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        use = training_moves(moves)
        rows = q[use].any((0, 2))
        query = q[use][:, rows].transpose(1, 0, 2)/4.
        raw = y['count'][use][:, rows].T > 0
        hit = raw & query.any(2)
        t, report = targets(query, hit)
        report.update(unaddressed=int((y['count'][use] > 0).sum()-hit.sum()),
                      commands=np.flatnonzero(use).tolist())
        d.update(rows=rows, use=use, target=t, report=report, hit=hit, query=query,
                 blocked=y['labels'][use] == 'BLOCK')
    return d


def mass(data, keys):
    counts = Counter(data[i]['group'] for i in keys)
    return {i: 1./(len(counts)*counts[data[i]['group']]) for i in keys}


def combine(blocks, data, keys):
    return np.vstack([blocks[i][data[i]['rows']] for i in keys])


def normalize(values, data, keys, w, params, name, channel=False):
    x = combine(values, data, keys)
    mu = w @ x
    var = w @ ((x-mu)**2)
    if channel:
        scale = np.sqrt(var)
        check((scale > 0).all(), 'nonconstant landmarks')
    else:
        scale = np.sqrt(var.sum())
        check(scale > 0, 'empty feature block')
    params[name+'_mean'], params[name+'_scale'] = mu, scale
    return {i: (v-mu)/scale for i, v in values.items()}


def streams(raw, use, data, keys, w, params):
    channels = {}
    for name in sorted(next(iter(raw.values()))):
        # Removing the per-row anchor mean and then the training cell mean cancels
        # the global anchor origin. Per-column scaling cancels its scalar energy.
        vals = {}
        for i, block in raw.items():
            v = block[name][:, use]
            vals[i] = v-v.mean(1, keepdims=True)
        channels[name] = normalize(vals, data, keys, w, params, name, True)
    return channels


def make_blocks(arm, hist, channels, data):
    d = data[hist]
    if arm == 'geometry':
        return [d['g']]

    def avg(names, layer):
        return sum(channels[c+layer][hist] for c in names)/len(names)

    if arm in ('B15', 'B33'):
        u, v = avg('HC', arm[1:]), avg('AME', arm[1:])
    else:
        subset = 'HC' if arm == 'mean_only' else 'HCAME'
        u, v = avg(subset, '15'), avg(subset, '33')
    if arm == 'slot':
        def broadcast(z):
            return z.reshape(-1, 390, z.shape[1]).mean(1).repeat(390, axis=0)
        u, v = broadcast(u), broadcast(v)
    parts = [d['g'], u, v]
    if arm == 'concat':
        return parts
    parts.append((shift(u) if arm == 'wrong_layer' else u)*v)
    if arm == 'no_edge':
        return parts
    m = .5*(u+v)
    src = shift(m) if arm == 'wrong_edge' else m
    parts.append(m*(m if arm == 'self' else neighbor(src, d['edge'])))
    return parts


def predict_field(x, q):
    return np.einsum('ajd,jd->aj', q, x, optimize=False)/4.


def locate(field, mask):
    check(np.isfinite(field).all() and np.array_equal(mask.any(1), USE), 'field')
    z = np.where(mask, field, -np.inf)
    return np.where(USE, z.argmax(1), -1), np.where(USE, z.max(1), np.nan)


def summarize(field, mask, moves):
    stats = np.full((len(moves), 7), np.nan)
    for a in np.flatnonzero(mask.any(1)):
        x = field[a, mask[a]]
        stats[a] = [x.max(), np.sort(x)[-10:].mean(), x.mean(), x.std(),
                    *moves[a], np.linalg.norm(moves[a])]
    return stats


def fit_fold(raw, data, keys, dest, anchor_groups, final):
    groups = {data[i]['group'] for i in keys}
    check(not groups.intersection(data[i]['group'] for i in dest), 'group leakage')
    use = np.isin(anchor_groups, list(groups))
    params = dict(use=use)
    weights = mass(data, keys)
    w = np.concatenate([np.full(data[i]['rows'].sum(), weights[i]/data[i]['rows'].sum())
                        for i in keys])
    check(np.isclose(w.sum(), 1.) and use.sum() >= 2, 'weights')
    channels = streams({i: raw[i] for i in keys+dest}, use, data, keys, w, params)
    t = np.vstack([data[i]['target'] for i in keys])
    info = dict(keys=keys, dest=dest, anchors=int(use.sum()), width={}, sources=len(t))
    check(len({data[i]['query'].shape[1] for i in keys}) == 1, 'equal command subset')
    output = {}
    for arm in BASE+(SWAPS if final else ()):
        test_only = arm in SWAPS
        scope = dest if test_only else keys+dest
        raw_parts = {i: make_blocks(arm, i, channels, data) for i in scope}
        parts = []
        fit = 'relation' if test_only else arm
        for k in range(len(raw_parts[scope[0]])):
            col = {i: raw_parts[i][k] for i in scope}
            name = fit+str(k)
            if test_only:
                parts.append({i: (v-params[name+'_mean'])/params[name+'_scale']
                              for i, v in col.items()})
            else:
                parts.append(normalize(col, data, keys, w, params, name))
        del raw_parts

        def design(i):
            return np.column_stack([p[i] for p in parts]+[np.ones(len(data[i]['g']))])

        if not test_only:
            x = np.vstack([design(i)[data[i]['rows']] for i in keys])
            if arm == 'direct':
                check(x.shape[1] == info['width']['relation'], 'matched capacity')
                coef, info['direct'] = direct(x, np.vstack([data[i]['query'] for i in keys]),
                                             np.vstack([data[i]['hit'] for i in keys]), w)
            else:
                gram = x.T*w
                coef = np.linalg.solve(gram @ x+.01*np.eye(x.shape[1]), gram @ t)
            params[fit+'_W'] = coef
            del x
        coef = params[fit+'_W']
        info['width'][arm] = len(coef)
        output[arm] = {}
        for i in dest:
            d = data[i]
            field = predict_field(design(i) @ coef, d['q'])
            mask = d['q'].any(2)
            top, peak = locate(field, mask)
            output[arm][i] = (summarize(field, mask, d['moves']), top, peak)
        del parts, col
        print('fit', len(keys), arm, flush=True)
    return output, params, info


def probability(x):
    return np.exp(-np.logaddexp(0., -x))


def calibrate(x, y, w):
    check(np.allclose(w.sum(), 1.) and 0 < y.sum() < len(y), 'risk data')
    mu = w @ x
    std = np.sqrt(w @ ((x-mu)**2))
    check((std > 0).all(), 'constant risk factor')
    a = np.column_stack(((x-mu)/std, np.ones(len(x))))
    beta = np.zeros(a.shape[1])
    pen = np.diag([.01]*x.shape[1]+[0.])
    for _ in range(20):
        p = probability(a @ beta)
        grad = a.T @ (w*(p-y))+pen @ beta
        hess = (a.T*(w*p*(1-p))) @ a+pen
        beta -= np.linalg.solve(hess, grad)
    check(np.linalg.norm(grad) < 1e-8, 'unconverged risk')
    return np.r_[beta[:-1]/std, beta[-1]-mu @ (beta[:-1]/std)]


def risks(data, train, dev, oof, pred, params):
    mass_by_case = mass(data, train)
    w = np.concatenate([np.full(data[i]['use'].sum(), mass_by_case[i]/data[i]['use'].sum())
                        for i in train])
    y = np.concatenate([data[i]['blocked'] for i in train]).astype(float)
    table = {i: {} for i in dev}
    for name in METHODS:
        private = name in ('action_only', 'field_only')
        arm = 'relation' if private else name
        cols = slice(4, 7) if name == 'action_only' else slice(4) if name == 'field_only' else slice(7)
        if name in SWAPS:
            b = params['risk_relation']
        else:
            x = np.vstack([oof[arm][i][0][data[i]['use'], cols] for i in train])
            b = calibrate(x, y, w)
            params['risk_'+name] = b
        for i in dev:
            v, top, peak = pred[arm][i]
            r = np.full(34, np.nan)
            r[USE] = probability(v[USE, cols] @ b[:-1]+b[-1])
            table[i][name] = r, top, peak
    return table


def main(out, feat, geom, fit, native, pin):
    fi, gi, pi, train, dev = inputs(feat, geom, fit)
    ix = index(native, pin)
    check(ix['feat'] == FEATURES and ix['files'].keys() == fi.keys(), 'features')
    data, raw = {}, {}
    for i in train+dev:
        data[i] = panel(geom, gi, i, i in train)
        block = read(native, i+'.npz', ix['files'][i])
        check(set(block) == {c+l for c in 'HCAME' for l in ('15', '33')} and
              all(a.shape == (len(data[i]['g']), 128) and np.isfinite(a).all()
                  for a in block.values()), 'raw dimensions')
        raw[i] = block
    basis = read(native, 'basis.npz', ix['basis'])
    np.testing.assert_array_equal(basis['ids'], np.load(fit/'anchors.npy', allow_pickle=False)[:128])
    tags = np.concatenate([np.repeat(data[i]['group'], len(data[i]['g'])) for i in train])
    anchor_groups = tags[basis['ids']]
    groups = sorted(set(data[i]['group'] for i in train))
    check(len(groups) == 14 and len(tags) == pi['train_cells'], 'groups')
    folds, oof = [], {m: {} for m in BASE}
    for k in range(2):
        left = groups[k::2]
        dest = [i for i in train if data[i]['group'] in left]
        keys = [i for i in train if i not in dest]
        values, params, info = fit_fold(raw, data, keys, dest, anchor_groups, False)
        for m in BASE:
            check(not set(oof[m]).intersection(dest), 'repeat')
            oof[m].update(values[m])
        info['params'] = save(out/f'fold{k}.npz', params)
        folds.append(info)
    oof_pin = save(out/'oof.npz', {m+i: oof[m][i][0] for m in BASE for i in train})
    pred, params, info = fit_fold(raw, data, train, dev, anchor_groups, True)
    table = risks(data, train, dev, oof, pred, params)
    info['params'] = save(out/'final.npz', params)
    folds.append(info)
    files = {}
    for i, rows in table.items():
        result = {key: np.column_stack([rows[m][k] for m in METHODS])
                  for k, key in enumerate(('risk', 'top', 'loc_score'))}
        check(np.isfinite(result['risk'][USE]).all() and np.isfinite(result['loc_score'][USE]).all(),
              'nonfinite prediction')
        files[i] = save(out/(i+'.npz'), result)
    reports = {i: data[i]['report'] for i in train}
    edges = {i: [int((data[i]['edge'] >= 0).any(1).sum()), len(data[i]['edge'])] for i in data}
    with (out/'index.json').open('x') as f:
        json.dump(dict(files=files, methods=METHODS, geom=GEOM, native=pin, folds=folds,
                       oof=oof_pin, train=reports, edges=edges), f, allow_nan=False)
    print('sealed', len(files), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]), sys.argv[6])
