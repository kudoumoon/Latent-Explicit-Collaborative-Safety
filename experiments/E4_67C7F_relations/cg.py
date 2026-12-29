"""C7-F1. Isolate kernel interactions and query resolution on the frozen C2 task."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.run import addresses, check, query, read, sha, shift, simplex
from experiments.E4_67C3_views.model import inputs, FIT, FEATURES, GEOM


SEED = 4672
REPLAYS = ('C', 'H', 'G', 'CG')
METHODS = ('CG', 'C_add_G', 'C_add_G_div3', 'C_add_G_trace', 'C_add_G_df',
           'C_add_G_CC', 'C_add_G_GG', 'C_add_G_wrong', 'C', 'H', 'G', 'HG', 'H_add_G')
NAMES = METHODS+tuple(k+'_8' for k in METHODS)


def channels(x, w, anchors):
    """Original C2 cross kernel and its diagonal before the Nyström map."""
    x = x-w@x
    d = np.einsum('ij,ij->i', x, x)
    scale = w @ d
    check(scale > 0, 'degenerate')
    return (x @ x[anchors].T) / scale, d / scale


def combine(name, k, factor):
    c, g = k['C'], k['G']
    if name in ('C', 'G', 'H'):
        return k[name]
    if name == 'CG':
        return (c+g+c*g)/3
    if name == 'HG':
        h = k['H']
        return (h+g+h*g)/3
    if name == 'H_add_G':
        return (k['H']+g)/2
    if name == 'C_add_G_CC':
        return (c+g+c*c)/3
    if name == 'C_add_G_GG':
        return (c+g+g*g)/3
    if name == 'C_add_G_wrong':
        return (c+g+c*k['shifted_G'])/3
    if name in ('C_add_G', 'C_add_G_df'):
        return (c+g)/2
    if name == 'C_add_G_div3':
        return (c+g)/3
    check(name == 'C_add_G_trace', 'kernel')
    return (c+g)*factor


def df(spectrum, lam):
    return float(np.sum(spectrum/(spectrum+lam)))


def match_df(spectrum, target):
    """Only the training design is used to match the CG linear smoother trace."""
    lo, hi = 1e-15, 1e6
    check(df(spectrum, lo) > target > df(spectrum, hi), 'unattainable trace')
    for _ in range(80):
        mid = (lo+hi)/2
        if df(spectrum, mid) > target:
            lo = mid
        else:
            hi = mid
    check(abs(df(spectrum, hi)-target) < 1e-8, 'unmatched trace')
    return hi


def fit_kernel(kernel, ids, w, y, target=None):
    """Same operations as C2 ridge. Only the df-matched contrast varies lambda."""
    k = kernel[ids]
    l = np.linalg.cholesky((k+k.T)/2+np.eye(len(ids))*1e-7)
    z = kernel @ np.linalg.inv(l.T)
    z -= w @ z
    train = w > 0
    zw = z[train].T*w[train]
    mu = w[train] @ y
    gram = zw @ z[train]
    spectrum = np.linalg.eigvalsh((gram+gram.T)/2)
    check(spectrum.min() >= -1e-11, 'training covariance')
    spectrum = np.maximum(spectrum, 0.)
    lam = .01 if target is None else match_df(spectrum, target)
    beta = np.linalg.solve(gram+lam*np.eye(len(ids)), zw @ (y-mu))
    prob = simplex(z[~train] @ beta+mu)
    return prob, dict(lam=lam, df=df(spectrum, lam), covariance_trace=float(gram.trace()))


def coarse(x):
    """Keep predicted mass of each 50cm interval but remove all within-bin structure."""
    check(x.ndim == 2 and x.shape[1] == 82, 'depth bins')
    v = x.copy()
    v[:, :80] = np.repeat(x[:, :80].reshape(-1, 8, 10).mean(2), 10, axis=1)
    return v


def fit_all(features, geometry, fit, fi, gi, train, dev):
    groups = Counter(gi[i]['group'] for i in train)
    weight, target = [], []
    xs = defaultdict(list)
    for i in train+dev:
        f, g = fi[i], gi[i]
        obs = read(geometry, i+'.npz', g['sha'])
        check(set(obs) == {'K', 'poses', 'moves', 'R'} | ({'target'} if i in train else set()),
              'input boundary')
        data = read(features, i+'.npz', f['sha'])
        _, camera = addresses(obs['K'], obs['poses'], obs['moves'])
        size = f['slots']*390
        if i in train:
            target.append(obs['target'])
            weight.append(np.full(size, 1/(len(groups)*groups[g['group']]*size)))
        else:
            weight.append(np.zeros(size))
        for key, x in (('C', data['C']), ('G', camera), ('H', data['H'])):
            check(len(x) == size and x.dtype == np.float64 and np.isfinite(x).all(), 'cells')
            xs[key].append(x)
    w, y = np.concatenate(weight), np.vstack(target)
    check(len(groups) == 14 and len(y) == 56160 and len(w)-len(y) == 47190
          and np.isclose(w.sum(), 1) and np.allclose(y.sum(1), 1.), 'training')
    ids = np.random.default_rng(SEED).choice(len(y), 512, replace=False)
    check(np.array_equal(np.load(fit/'anchors.npy', allow_pickle=False), ids), 'C2 anchors')
    kernel, diagonal = {}, {}
    for name in ('C', 'G', 'H'):
        x = np.vstack(xs.pop(name))
        kernel[name], diagonal[name] = channels(x, w, ids)
        if name == 'G':
            kernel['shifted_G'], diagonal['shifted_G'] = channels(shift(x), w, ids)
        del x
    scale = float((w @ combine('CG', diagonal, None))/(w @ (diagonal['C']+diagonal['G'])))
    result, params = {}, {}
    for m in METHODS:
        target = params['CG']['df'] if m == 'C_add_G_df' else None
        result[m], params[m] = fit_kernel(combine(m, kernel, scale), ids, w, y, target)
        params[m]['kernel_trace'] = float(w @ combine(m, diagonal, scale))
        print('fit', m, params[m], flush=True)
    check(abs(params['C_add_G_trace']['kernel_trace']-params['CG']['kernel_trace']) < 1e-10,
          'unmatched raw trace')
    return result, params, ids


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, allow_nan=False)
    return sha(path)


def both_resolutions(probs, weights):
    values = {}
    for m in METHODS:
        for key, p in ((m, probs[m]), (m+'_8', coarse(probs[m]))):
            values[key+'_score'], values[key+'_loc'] = query(p, weights)
    return values


def predict(out, feat, geom, fit):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    fi, gi, pi, train, dev = inputs(feat, geom, fit)
    result, params, ids = fit_all(feat, geom, fit, fi, gi, train, dev)
    receipts = {}
    errors = {k: 0. for m in REPLAYS for k in (m, m+'_score')}
    cursor = 0
    for i in dev:
        base = read(fit, i+'.npz', pi['predictions'][i])
        obs = read(geom, i+'.npz', gi[i]['sha'])
        weights, _ = addresses(obs['K'], obs['poses'], obs['moves'])
        block = slice(cursor, cursor+weights.shape[1])
        cursor = block.stop
        data = {m: prob[block] for m, prob in result.items()}
        data.update(both_resolutions(data, weights))
        for k in errors:
            np.testing.assert_allclose(data[k], base[k], atol=1e-10, rtol=0)
            errors[k] = max(errors[k], float(np.max(np.abs(data[k]-base[k]))))
        for m in REPLAYS:
            check(np.array_equal(data[m+'_loc'], base[m+'_loc']), 'C2 address replay')
        file = out/(i+'.npz')
        with file.open('xb') as f:
            np.savez(f, **data)
        receipts[i] = sha(file)
        print('sealed', i, flush=True)
    check(cursor == 47190, 'dev cells')
    write(out/'index.json', dict(seed=SEED, params=params, anchors=ids.tolist(), methods=METHODS,
                                  inputs=[FEATURES, GEOM, FIT], errors=errors, files=receipts))


def paired(groups, values):
    z = np.asarray(values, float)
    g = np.asarray(groups)
    check(len(z) == len(g) > 0 and np.isfinite(z).all(), 'pair data')
    means = np.array([z[g == key].mean() for key in np.unique(g)])
    leave = None
    if len(means) > 1:
        loo = (means.sum()-means)/(len(means)-1)
        leave = [float(loo.min()), float(loo.max())]
    return dict(total=float(z.sum()), macro=float(means.mean()), n=len(z), groups=len(means),
                pos=int((z > 0).sum()), neg=int((z < 0).sum()), leave=leave,
                group_pos=int((means > 0).sum()), group_neg=int((means < 0).sum()))


def aggregate(rows):
    g, _, _, values = zip(*rows)
    cols = dict(zip(NAMES, np.asarray(values, float).T, strict=True))
    stats = {}
    for m, v in cols.items():
        stats[m] = paired(g, v)
        stats[m]['diff'] = paired(g, cols['CG']-v)
        if m in METHODS:
            stats[m]['fine_minus_coarse'] = paired(g, v-cols[m+'_8'])
    return stats


def score(out, geom, pred, pin):
    check(sha(pred/'index.json') == pin and (pred/'exit').read_text().strip() == '0'
          and sha(geom/'index.json') == GEOM, 'sealed upstream')
    ix = json.loads((pred/'index.json').read_bytes())
    gi = json.loads((geom/'index.json').read_bytes())
    check(ix['inputs'] == [FEATURES, GEOM, FIT] and ix['methods'] == list(METHODS)
          and set(ix['files']) == {i for i in gi if gi[i]['split'] == 'dev'}, 'split')
    metrics, records = defaultdict(list), []
    for i, digest in ix['files'].items():
        group = gi[i]['group']
        data = read(pred, i+'.npz', digest)
        obs = read(geom, i+'.npz', gi[i]['sha'])
        truth = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        weights, _ = addresses(obs['K'], obs['poses'], obs['moves'])
        for k, value in both_resolutions(data, weights).items():
            check(np.array_equal(value, data[k]), 'score replay '+k)
        scores = np.column_stack([data[m+'_score'] for m in NAMES])
        loc = np.column_stack([data[m+'_loc'] for m in NAMES])
        hist = truth['hist']
        y = truth['labels'].tolist()

        def add(key, a, value):
            check(len(value) == len(NAMES), 'method order')
            metrics[key].append((group, i, a, np.asarray(value, float).tolist()))

        err = [((data[m]-hist)**2).sum(1).mean() for m in METHODS]
        err += [((coarse(data[m])-hist)**2).sum(1).mean() for m in METHODS]
        add('hist_loss', -1, err)
        for a in range(34):
            pts = truth['count'][a]
            label = 'STOP' if a == 1 else y[a]
            hit = np.zeros(len(NAMES), dtype=bool)
            valid = loc[a] >= 0
            hit[valid] = pts[loc[a, valid]] > 0
            check(not pts.any() or label == 'BLOCK', 'label')
            if label == 'BLOCK':
                add('top', a, hit)
                add('supported' if pts.any() else 'missing', a, hit)
                add('unaddressed', a, ~valid)
                if a == 0:
                    add('original', a, hit)
            records.append(dict(g=group, i=i, a=a, label=label, supported=bool(pts.any()),
                                loc=loc[a].tolist(), hit=hit.tolist(), score=scores[a].tolist()))
        for a in range(6, 20):
            b = a+14
            if {y[a], y[b]} == {'BLOCK', 'FREE'}:
                if y[b] == 'BLOCK':
                    a, b = b, a
                gap = scores[a]-scores[b]
                add('rank', a, (gap > 0)+.5*(gap == 0))
                add('ties', a, gap == 0)
                eligible = (loc[a] >= 0) & (loc[b] >= 0) & (loc[a] != loc[b]) & (gap > 0)
                both = np.zeros(len(NAMES), dtype=bool)
                both[eligible] = truth['unique'][a-6, loc[a, eligible]] > 0
                add('strict', a, both)
    required = dict(hist_loss=23, top=139, supported=105, missing=34, unaddressed=139,
                    original=8, rank=55, ties=55, strict=55)
    check(len(records) == 782 and {k: len(v) for k, v in metrics.items()} == required, 'counts')
    stats = {k: aggregate(rows) for k, rows in metrics.items()}
    for m, hits, ranks in [('C', 83, 35), ('G', 64, 32), ('H', 86, 34), ('CG', 87, 35)]:
        check(stats['top'][m]['total'] == hits and stats['rank'][m]['total'] == ranks, 'C2 '+m)
    private = write(out/'private.json', dict(records=records, rows=metrics,
                                             methods={k: NAMES for k in metrics}))
    write(out/'summary.json', dict(pin=pin, private=private, params=ix['params'],
                                   errors=ix['errors'], inputs=ix['inputs'], stats=stats))
    print('verified', len(records), len(metrics), flush=True)


if __name__ == '__main__':
    out, stage, *args = sys.argv[1:]
    if stage == 'predict':
        predict(Path(out), *map(Path, args))
    elif stage == 'score':
        score(Path(out), Path(args[0]), Path(args[1]), args[2])
    else:
        raise ValueError(stage)
