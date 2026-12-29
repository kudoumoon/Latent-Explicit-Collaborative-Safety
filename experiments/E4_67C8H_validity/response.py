"""C8-H3. Same-pose C5 family folds, then sealed three-way transfer to observed C4."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from docs.goal.M2_EVIDENCE_ROLES.verify import archive
from experiments.E4_67C2_local.run import check, sha
from experiments.E4_67C5_value.panel import EVENTS, STATES, K

CLASSES = ('keep', 'remove', 'move')
RIDGE = .01
COMMON = ('H_delta', 'H_norm', 'H_norm_sq', 'H_unit', 'H4', 'H8', 'H_other',
          'H_global', 'C4_proj', 'RGB', 'RGB_stat', 'depth')
EXTRA = ('prefix', 'direct', 'update', 'VAE')
COMBINED = dict(cheap=('RGB_stat', 'depth'),
                cheap_H=('RGB_stat', 'depth', 'H_delta'),
                cheap_other=('RGB_stat', 'depth', 'H_other'))


def save(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, allow_nan=False, sort_keys=True)
    return sha(path)


def tiles(change, loc):
    h, w = change.shape[:2]
    tile = ((np.arange(h)+.5)*15//h)[:, None]*26 + (np.arange(w)+.5)*26//w
    return [change[tile == p] for p in loc]


def stats(d):
    # Averages over pixels within each channel, including unchanged pixels.
    check(len(d) and np.isfinite(d).all(), 'empty or invalid block')
    return np.hstack([np.maximum(d, 0).mean(0), np.maximum(-d, 0).mean(0),
                      (d > 0).mean(0), (d < 0).mean(0)])


def cheap_inputs(rgb, depth, loc):
    check(rgb.dtype == np.uint8 and rgb.shape == (2, 480, 832, 3), 'RGB format')
    check(depth.shape == (2, 60, 80) and np.isfinite(depth).all(), 'depth format')
    check(loc.shape == (2,) and loc.dtype.kind in 'iu' and loc[0] != loc[1]
          and ((loc >= 0) & (loc < 390)).all(), 'historical addresses')
    pixels = tiles(rgb[1].astype(float)-rgb[0].astype(float), loc)
    low = tiles(depth[1].astype(float)-depth[0].astype(float), loc)
    return dict(RGB=np.stack(pixels).reshape(2, 3072), RGB_stat=np.stack(list(map(stats, pixels))),
                depth=np.stack(list(map(stats, low))))


def hidden_inputs(h, loc, proj):
    a, b = h[:, loc]
    d = b-a
    n = np.linalg.norm(d, axis=1, keepdims=True)
    direction = np.divide(d, n, out=np.zeros_like(d), where=n > 0)
    whole = (h[1]-h[0]).mean(0)
    return dict(H_delta=d, H_norm=n, H_norm_sq=np.hstack((n, n*n)), H_unit=direction,
                H4=a, H8=b, H_other=d[::-1], H_global=np.stack((whole, whole)), C4_proj=d @ proj)


def observations(pack, i, entry, pin):
    cam, obs = pack/'numeric'/f'{i:03d}.npz', pack/f'{i:03d}.npz'
    check(sha(cam) == entry['file'] and sha(obs) == pin, f'input {i}')
    with np.load(cam, allow_pickle=False) as f, np.load(obs, allow_pickle=False) as o:
        pose, rgb, loc = f['camera_cv'], f['rgb'], o['loc']
        check(np.array_equal(pose[4], pose[8]) and np.array_equal(f['K_rgb'], K), 'registration')
        if 'prefix' in entry:
            check(hashlib.sha256(rgb[:5].tobytes()).hexdigest() == entry['prefix'], 'prefix')
        return loc, cheap_inputs(rgb[[4, 8]], o['dep'][[4, 8]], loc)


def extract(stage, proj):
    from experiments.E4_67C4_safety import change
    from experiments.E4_67C5_value import geometry
    from experiments.E4_67C5_value.signals import pool, tensor

    c5 = stage == 'C5'
    if c5:
        pack, entries = archive(stage, 'value', 's67c5panel1', 'index.json')
        gpu, ix = archive(stage, 'value', 's67c5gpu1', 'index.json')
        index, panel, pin, size = geometry.INPUT, pack/'panel.json', geometry.PANEL, 168
    else:
        check(stage == 'C4', 'unknown panel')
        pack, entries = archive(stage, 'safety', 's67c4scene1', 'index.json')
        gpu, ix = archive(stage, 'safety', 's67c4gpu1', 'index.json')
        index, panel, pin, size = change.SCENES, pack/'truth.json', change.PANEL, 108
    check(sha(panel) == pin and sha(pack/'index.json') == ix['source'] == index
          and len(ix['records']) == len(entries) == size, 'source alignment')
    records = json.loads(panel.read_bytes())
    check(len(records) == (168 if c5 else 180), 'panel size')
    if not c5:
        records = [r for r in records if r['seen']]
    expected = list(range(168)) if c5 else [i for i in range(108) if i % 6 < 5]
    check([r['i'] for r in records] == expected, 'registered subset')
    blocks, ids = [], []
    for i, row in zip(expected, records, strict=True):
        rec = ix['records'][i]
        loc, x = observations(pack, i, entries[i], row['obs'])
        group, slot = divmod(i, 7 if c5 else 6)
        if slot == 0:
            addresses = loc.copy()
        check(np.array_equal(loc, addresses), 'old addresses changed')
        h = tensor(gpu/f'{i:03d}.pt', rec['file'], (4, 30, 52, 2048))
        x.update(hidden_inputs(pool(h[1:3]), loc, proj))
        if c5:
            if slot == 0:
                p = tensor(gpu/f'prefix{group:03d}.pt', rec['prefix'], (2, 30, 52, 2048))
                early = pool(p)[1, loc]
            check(rec['prefix'] == ix['records'][group*7]['prefix']
                  and entries[i]['prefix'] == entries[group*7]['prefix'], 'prefix identity')
            z = tensor(gpu/f'z{i:03d}.pt', rec['zfile'], (1, 32, 4, 30, 52))
            v = pool(z[0].permute(1, 2, 3, 0))
            x.update(prefix=early, direct=x['H8']-early, update=x['H4']-early,
                     VAE=v[2, loc]-v[1, loc])
        blocks.append(x)
        ids.extend(dict(i=i, group=group, side=s, address=int(loc[s])) for s in range(2))
        if slot == 0:
            print(stage, 'layout', group, flush=True)
    data = {k: np.vstack([x[k] for x in blocks]) for k in blocks[0]}
    check(set(data) == set(COMMON+(EXTRA if c5 else ())) and
          all(x.dtype == np.float64 and np.isfinite(x).all() for x in data.values()), 'channels')
    return data, ids, records, dict(index=index, panel=pin, gpu=sha(gpu/'index.json'))


def labels(records, c5):
    rows = []
    for j, r in enumerate(records):
        choices = EVENTS if c5 else STATES
        group, slot = divmod(j, len(choices))
        event = r['event' if c5 else 'state']
        check(r['group'] == group and event == choices[slot], 'layout/event')
        for s in range(2):
            y = int(event == f'remove{s}') + 2*int(event == f'move{s}')
            rows.append(dict(event=event, target=y, own_color=event == f'color{s}'))
    check(np.bincount([r['target'] for r in rows], minlength=3).tolist() ==
          ([240, 48, 48] if c5 else [144, 36, 0]), 'class counts')
    return rows


def readout(train, test, y):
    """Train-only centering and total variance. Equal class mass, unpenalized intercept."""
    n = len(y)
    counts = np.bincount(y, minlength=3)
    check(len(counts) == 3 and counts.min() > 0, 'training classes')
    w = 1/(3*counts[y])
    targets = np.eye(3)[y]
    mean = w @ targets
    root = np.sqrt(w)[:, None]
    params = dict(y=y, weights=w, intercept=mean)
    kernels = {}
    for name, z in test.items():
        x = train[name]
        mu = w @ x
        centered = x-mu
        scale = np.sqrt(w @ (centered**2).sum(1))
        check(np.isfinite(scale) and scale > 0 and np.any(x != x[0]), 'degenerate '+name)
        params[name+'_mu'] = mu
        params[name+'_scale'] = scale
        f = centered/scale
        kernels[name] = np.vstack((f, (z-mu)/scale)) @ f.T
    arms = {k: (k,) for k in kernels}
    arms.update(COMBINED)
    predictions = {}
    for name, names in arms.items():
        k = sum(kernels[key] for key in names)/len(names)
        system = root*k[:n]*root.T + RIDGE*np.eye(n)
        dual = root*np.linalg.solve(system, root*(targets-mean))
        params[name+'_dual'] = dual
        predictions[name] = k[n:] @ dual + mean
        check(np.isfinite(predictions[name]).all(), 'nonfinite '+name)
    return predictions, params


def predict(c5, c4, ids, y):
    families = np.array([r['group']//4 for r in ids])
    scores = dict(C5=[None]*len(ids), C4=[None]*len(c4['H_delta']))
    parameters = {}
    for fold in range(7):
        fit = np.flatnonzero(families != fold)
        training = {k: x[fit] for k, x in c5.items()}
        if fold == 6:
            stage, test, valid = 'C4', c4, np.arange(len(scores['C4']))
            check(len(fit) == 336 and len(valid) == 180, 'transfer sizes')
        else:
            stage, valid = 'C5', np.flatnonzero(families == fold)
            test = {k: x[valid] for k, x in c5.items()}
            check(len(fit) == 280 and len(valid) == 56, 'family sizes')
        p, params = readout(training, test, y[fit])
        params.update(fit=fit, valid=valid)
        parameters.update({f'{stage}_{fold}_{k}': v for k, v in params.items()})
        for j, i in enumerate(valid):
            check(scores[stage][i] is None, 'overlapping folds')
            scores[stage][i] = {k: x[j].tolist() for k, x in p.items()}
    return scores, parameters



def metrics(y, color, scores):
    p = scores.argmax(1)
    matrix = np.bincount(3*y+p, minlength=9).reshape(3, 3)
    counts = matrix.sum(1)
    recall = [float(a/b) if b else None for a, b in zip(matrix.diagonal(), counts)]
    macro = float(np.mean([v for v in recall if v is not None]))
    margin = scores[:, 1:].max(1)-scores[:, 0]
    changed = np.flatnonzero(y != 0)
    check(len(changed) and np.all(y[changed ^ 1] == 0), 'paired comparator')
    d = margin[changed]-margin[changed ^ 1]
    wins, ties = int((d > 0).sum()), int((d == 0).sum())
    return dict(n=len(y), confusion=matrix.tolist(), recall=recall, macro=macro,
                move_fp=int(((p == 2) & (y != 2)).sum()),
                color_fp=int((p[color] != 0).sum()), color_n=int(color.sum()),
                pair=dict(n=len(d), wins=wins, ties=ties, rate=(wins+.5*ties)/len(d)))


def aggregate(rows):
    check(all(a['i'] == b['i'] and a['side'] == 0 and b['side'] == 1
              for a, b in zip(rows[::2], rows[1::2], strict=True)), 'pair order')
    y = np.array([r['target'] for r in rows])
    color = np.array([r['own_color'] for r in rows])
    m = {k: metrics(y, color, np.array([r['scores'][k] for r in rows]))
         for k in rows[0]['scores']}
    deltas = {}
    comparisons = [('H_delta', k) for k in m if k != 'H_delta']
    comparisons.extend([('cheap_H', 'cheap'), ('cheap_H', 'cheap_other')])
    for a, b in comparisons:
        deltas[a+'-'+b] = dict(macro=m[a]['macro']-m[b]['macro'],
                               pair=m[a]['pair']['rate']-m[b]['pair']['rate'])
    return dict(methods=m, differences=deltas)


def evaluate(rows, c5):
    result = dict(all=aggregate(rows))
    expected = (336, 48, 96) if c5 else (180, 36, 36)
    for v in result['all']['methods'].values():
        check((v['n'], v['color_n'], v['pair']['n']) == expected, 'evaluation scope')
    if c5:
        # Delete-family sensitivity on fixed out-of-fold predictions, without refitting.
        result['folds'] = [aggregate([r for r in rows if r['group']//4 == f]) for f in range(6)]
        result['omit'] = [aggregate([r for r in rows if r['group']//4 != f]) for f in range(6)]
    return result


def main(out):
    import torch
    from experiments.E4_67C4_safety.change import B

    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    torch.set_num_threads(1)
    folder, fit = archive('C4', 'safety', 's67c4fit1', 'index.json')
    check(sha(folder/'fitted.npz') == fit['model'] == B, 'frozen projection')
    with np.load(folder/'fitted.npz', allow_pickle=False) as f:
        proj = f['joint__H']/f['H_scale']
    check(proj.shape == (2048, 8) and np.isfinite(proj).all(), 'C4 joint shape')
    c5, ids5, panel5, pins5 = extract('C5', proj)
    c4, ids4, panel4, pins4 = extract('C4', proj)
    pins = dict(C4=pins4, C5=pins5, projection=B, fit_index=sha(folder/'index.json'))
    with (out/'response_inputs.npz').open('xb') as stream:
        np.savez(stream, **{s+'_'+k: v for s, data in [('C5', c5), ('C4', c4)]
                            for k, v in data.items()})
    pins['inputs'] = sha(out/'response_inputs.npz')
    y5 = labels(panel5, True)
    predictions, params = predict(c5, c4, ids5, np.array([r['target'] for r in y5]))
    with (out/'response_fit.npz').open('xb') as stream:
        np.savez(stream, ridge=RIDGE, **params)
    pins['fit'] = sha(out/'response_fit.npz')
    pending = {s: [dict(**row, scores=p) for row, p in zip(ids, predictions[s], strict=True)]
               for s, ids in [('C5', ids5), ('C4', ids4)]}
    pins['predictions'] = save(out/'response_predictions.json', pending)
    # Join transfer events only after all prediction scores have been written.
    rows = {s: [dict(**row, **label) for row, label in zip(pending[s], targets, strict=True)]
            for s, targets in [('C5', y5), ('C4', labels(panel4, False))]}
    pins['rows'] = save(out/'response.json', rows)
    summary = dict(classes=CLASSES, ridge=RIDGE, kernels=COMBINED, pins=pins,
                   C5=evaluate(rows['C5'], True), C4=evaluate(rows['C4'], False),
                   dimensions={k: v.shape[1] for k, v in c5.items()},
                   zero_delta={s: int((data['H_norm'] == 0).sum())
                               for s, data in [('C5', c5), ('C4', c4)]})
    print('response summary', save(out/'response_summary.json', summary), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
