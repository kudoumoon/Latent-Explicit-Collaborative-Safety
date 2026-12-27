"""D1: align all sealed predictions before consuming any development references."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_67C9_motion.metrics import LENGTH, PAIRS
from experiments.E4_67C9_motion.score import dispatch
from experiments.E4_67C10_evidence.risk_score import brief, score, transition
from wms.safemove import require
from wms.smb import Development
from .intake import dump, digest
from .risk_train import GROUPS, METHODS, PINS


def parse(dirs, seal):
    data, choices = {}, {}
    for i, folder in enumerate(dirs):
        require((folder/'exit').read_text().strip() == '0', 'fit exit')
        done = json.loads((folder/'done.json').read_bytes())
        require(done['part'] == i and set(done['methods']) == set(GROUPS[i])
                and done['origin'] == seal, 'fit inventory')
        for name, row in done['methods'].items():
            path = folder/(name+'.npz')
            audit = folder/(name+'.json')
            require(digest(path) == row['scores'] and digest(audit) == row['fit'], 'fit seal')
            cv = json.loads(audit.read_bytes())
            choices[name] = {k: cv[k] for k in ('grid', 'pooled', 'selected')}
            with np.load(path, allow_pickle=False) as f:
                values = {k: f[k] for k in f.files if not k.endswith('_weight')}
            require(all(v.shape == (90, 34) and v.dtype == np.float64
                        and np.isfinite(v).all() for v in values.values()), 'prediction matrix')
            data[name] = values
    require(set(data) == set(METHODS), 'incomplete D1')
    return data, choices


def align(data, index, key):
    z = {name: values[key].ravel()[index] for name, values in data.items()}
    for name in ('P', 'L'):
        require(np.array_equal(z[name], z[name][:, [0, 0, 0]]), 'position or terminal drift')
    h = data['G_H']
    addition = h[key+'_content'].ravel()[index]
    for j in (1, 2):
        z['exchange'+str(j)] = z['G_H']-addition+np.roll(addition, j, axis=1)
    z['shift_only'] = h[key+'_shift'].ravel()[index]
    return z


def differences(scores, y, gate, scenes):
    valid = gate & (LENGTH > 0) & (y != 2)
    i, j = PAIRS.T
    good = valid[:, i] & valid[:, j]
    same = np.triu(LENGTH[:, None] == LENGTH, 1)
    g, p, a, b = np.nonzero(good[..., :, None] & good[..., None, :] & same)

    def operator(x):
        delta = x[:, i]-x[:, j]
        return delta[g, p, a]-delta[g, p, b]

    true = operator(y.astype(float))
    keys, ids = np.unique(np.asarray(scenes), return_inverse=True)
    require(len(keys) == 22 and len(np.unique(ids[g])) == 22, 'relative scenes')
    metrics, by_scene = {}, {}
    for k, x in scores.items():
        pred = operator(x)
        err = (pred-true)**2
        stable, event = true == 0, true != 0
        sign = np.sign(true)*pred
        means = np.bincount(ids[g], weights=err)/np.bincount(ids[g])
        by_scene[k] = means
        metrics[k] = dict(n=len(err), changing=int(event.sum()), mse=float(err.mean()),
                          scene_mse=float(means.mean()), zero_interaction_mse=float(err[stable].mean()),
                          changed_mse=float(err[event].mean()), right=int((sign > 1e-9).sum()),
                          wrong=int((sign < -1e-9).sum()), tied=int((event & (abs(sign) <= 1e-9)).sum()))
    return metrics, by_scene


def absolute_details(s, y, gate, scenes):
    valid = gate & (LENGTH > 0) & (y != 2)
    ids = np.asarray(scenes)
    p = expit(s)
    per_scene = []
    for key in np.unique(ids):
        idx = (ids == key)[:, None, None] & valid
        require(idx.any(), 'scene without an eligible action')
        per_scene.append(float(((p[idx]-y[idx])**2).mean()))
    i, j = PAIRS.T
    paired = valid[:, i] & valid[:, j]
    constant = paired & (y[:, i] == y[:, j])
    delta = p[:, i]-p[:, j]
    both = constant[..., :, None] & constant[..., None, :]
    same_length = np.triu(LENGTH[:, None] == LENGTH, 1)
    dd = (delta[..., :, None]-delta[..., None, :])[same_length & both]
    drift = {}
    for name, keep in [('unchanged', constant), ('stable_block', constant & (y[:, i] == 1)),
                       ('stable_free', constant & (y[:, i] == 0)), ('changed', paired & ~constant)]:
        values = delta[keep]
        drift[name] = dict(n=int(keep.sum()),
                           mad=float(abs(values).mean()) if len(values) else None,
                           rms=float(np.sqrt((values**2).mean())) if len(values) else None)
    return dict(scenes=len(per_scene), scene_brier=float(np.mean(per_scene)),
                constant_rectangles=len(dd), constant_mse=float((dd**2).mean()) if len(dd) else None,
                drift=drift)


def uncertainty(d):
    n = len(d)
    rng = np.random.default_rng(90453)
    boot = d[rng.integers(n, size=(10000, n))].mean(1)
    leave = (d.sum()-d)/(n-1)
    return dict(mean=float(d.mean()), ci=np.quantile(boot, [.025, .975]).tolist(),
                leave=[float(leave.min()), float(leave.max())], improved=int((d < 0).sum()),
                worse=int((d > 0).sum()))


def main(root, prep, out, seal, dirs):
    source, fits = parse(dirs, seal)
    info = json.loads((prep/'done.json').read_bytes())
    require(digest(prep/'done.json') == PINS['prep1']
            and digest(prep/'private.json') == info['mapping'], 'dispatch')
    ix, y, gate, scenes = dispatch(Development(root, split='dev'), prep)
    absolute = align(source, ix, 'absolute')
    relative = align(source, ix, 'relative')
    report = {k: brief(score(v, y, gate, scenes)) for k, v in absolute.items()}
    for k, s in absolute.items():
        report[k]['stability'] = absolute_details(s, y, gate, scenes)
    delta, means = differences(relative, y, gate, scenes)
    drift = report['G']['stability']['drift']
    require(drift['unchanged']['n']+drift['changed']['n'] == 2942
            and delta['G']['n'] == 10893, 'D1 evaluation cohort')
    contrasts = {}
    for new, old in ([('G_H', k) for k in absolute if k != 'G_H']
                     + [('G_static_H', 'G_static'), ('P_H', 'P'), ('G', 'G0'), ('G', 'G_static')]):
        c = transition(absolute[new], absolute[old], y, gate, scenes)
        del c['by_scene']
        contrasts[new+'-vs-'+old] = dict(absolute=c, relative=uncertainty(means[new]-means[old]))
    summary = dict(absolute=report, relative=delta, comparisons=contrasts, training=fits)
    with (out/'private.npz').open('xb') as f:
        np.savez(f, ix=ix, y=y, gate=gate, **{f'a_{k}': v for k, v in absolute.items()},
                 **{f'r_{k}': v for k, v in relative.items()})
    dump(out/'done.json', dict(upstream=[digest(p/'done.json') for p in dirs],
                               predictions=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    root, prep, out, seal, *folders = sys.argv[1:]
    main(root, Path(prep), Path(out), seal, list(map(Path, folders)))
