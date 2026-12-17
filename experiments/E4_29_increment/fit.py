"""Fixed CPU readouts. Never use the target clip as a predictor input."""
from itertools import product

import numpy as np

from .run import (KEYS, SEEDS, SHAPE, SIDES, WORLDS, check, differences, digest,
                  read, saved, table, toggles, write)


def bf(path, shape, pin):
    raw = read(path, shape, np.uint16)
    check(digest(raw) == pin, str(path))
    x = (raw.astype(np.uint32) << 16).view(np.float32)
    check(np.isfinite(x).all(), str(path))
    return x


def pool(x, side):
    """Time × height × width × channel, commanded half first."""
    halves = np.split(x, 2, axis=2)
    cells = []
    for half in halves if side == 'left' else halves[::-1]:
        a = half.astype(np.float64)
        axes = (1, 2, 3)
        cm = a.mean(axis=(1, 2))
        cells.extend([a.mean(axes), a.std(axes), np.abs(a).mean(axes),
                      np.sqrt((cm**2).mean(1))])
    return np.concatenate(cells)


def latent(x, side):
    return pool(x.transpose(1, 2, 3, 0), side)


def extract(ref, folder, events):
    write_rows = table(events, 'write', 'seed world')
    enc = table(events, 'encode', 'seed world')
    query = table(events, 'query', 'seed world side n')
    data = {k: [] for k in ('current', 'b33', 'b27', 'noise', 'v', 'clean', 'residual')}
    tokens = (4, 30, 52, 2048)
    for seed in SEEDS:
        cur = read(folder / f'current_{seed}.npy', (32, 30, 52), np.float32)
        fp16 = cur.astype(np.float16)
        check(np.isfinite(cur).all() and np.array_equal(cur, fp16)
              and all(digest(fp16) == enc[seed, w]['initial'] for w in WORLDS), 'current')
        noise = [bf(folder / f'noise_{seed}_{n}.npy', SHAPE, query[seed, 'O', 'left', n]['noise'])
                 for n in (0, 1)]
        for w in WORLDS:
            pin = write_rows[seed, w]['hidden'][3]
            hist = bf(folder / f'b33_{seed}_{w}.npy', tokens, pin)
            for side in SIDES:
                base = np.r_[float(side == 'right'), latent(cur[:, None], side)]
                h = pool(hist, side)
                for n in (0, 1):
                    stem = f'{seed}_{w}_{side}_{n}.npy'
                    pin = query[seed, w, side, n]
                    z = bf(folder / ('b27_'+stem), tokens, pin['hashes']['27'])
                    v = saved(ref / ('pred_'+stem), pin)
                    clean = noise[n]-v
                    data['current'].append(base)
                    data['b33'].append(h)
                    data['b27'].append(pool(z, side))
                    for key, a in [('noise', noise[n]), ('v', v), ('clean', clean),
                                   ('residual', clean-cur[:, None])]:
                        data[key].append(latent(a, side))
    return {k: np.stack(v) for k, v in data.items()}


def ridge(x, y, test):
    mu = x.mean(0)
    sd = x.std(0)
    active = np.ptp(x, axis=0) > 0
    z = (x[:, active]-mu[active])/sd[active]
    t = (test[:, active]-mu[active])/sd[active]
    lam = 0.01 * len(x)
    beta = np.linalg.solve(z.T @ z + lam*np.eye(z.shape[1]), z.T @ (y-y.mean()))
    return y.mean() + t @ beta


def crossfit(x, y, pre):
    design = x.reshape(*y.shape, -1)
    if pre:
        check(np.array_equal(design[..., 0, :], design[..., 1, :]), 'pre-noise drift')
        design = design[..., :1, :]
    target = y.mean(-1, keepdims=True) if pre else y
    pred = np.empty_like(target, dtype=float)
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        xf = design[train].reshape(-1, design.shape[-1])
        xt = design[i].reshape(-1, design.shape[-1])
        pred[i] = ridge(xf, target[train].ravel(), xt).reshape(target[i].shape)
    check(np.isfinite(pred).all(), 'nonfinite prediction')
    return np.repeat(pred, 2, axis=-1) if pre else pred


def evaluate(y, pred):
    d, p = differences(y), differences(pred)
    residual = p-d
    gain = d*np.sign(p)/2
    order = np.where(p == 0, .5, (p*d > 0).astype(float))
    axes = (1, 2)
    delta_delta = {}
    for j, key in enumerate(('same', 'opposite')):
        errors = [v**2 for _, flip, _, v in toggles(residual) if j == flip]
        delta_delta[key+'_dd_mse'] = np.mean(errors, 0)
    group = dict(gain=gain.mean(axes), delta_mse=(residual**2).mean(axes),
                 centered_delta_mse=residual.var(axes), **delta_delta,
                 mean_mse=((pred.mean(-1)-y.mean(-1))**2).mean(axes),
                 outcome_mse=((pred-y)**2).mean((1, 2, 3)))
    return dict(**{k: float(v.mean()) for k, v in group.items()},
                order=float(order[d != 0].mean()) if np.any(d != 0) else None,
                prediction_ties=int((p == 0).sum()), chosen_loss=float(y.mean()-gain.mean()),
                gains=group['gain'].tolist(), by_layout={k: v.tolist() for k, v in group.items()})


def analyze(root, ref, folder, events, y):
    x = extract(ref, folder, events)
    pre = {'mean', 'current', 'b33'}
    base = ['current', 'b33']
    controls = ['noise', 'v', 'clean', 'residual']
    specs = dict(mean=[], current=['current'], b33=base, b27=base+['b27'],
                 joint_controls=base+controls)
    specs.update({k: base+[k] for k in controls})
    stats = {}
    predictions = []
    for name, fields in specs.items():
        design = np.column_stack([x[k] for k in fields]) if fields else np.ones((len(KEYS), 1))
        pred = crossfit(design, y, name in pre)
        stats[name] = dict(width=design.shape[1], pre_noise=name in pre, **evaluate(y, pred))
        for key, estimate in zip(KEYS, pred.ravel(), strict=True):
            predictions.append(dict(model=name, seed=key[0], world=key[1], side=key[2],
                                    n=key[3], estimate=estimate))
    write(root, 'predictions.jsonl', predictions)
    draws = np.random.default_rng(429).integers(12, size=(10000, 12))
    comparisons = {}
    b = stats['b27']
    for name, v in stats.items():
        if name != 'b27':
            g = np.asarray(b['gains'])-v['gains']
            comparisons[name] = dict(gain_difference=g.mean(), wins=int((g > 0).sum()),
                                     ci95=np.percentile(g[draws].mean(1), [2.5, 97.5]).tolist())
    selected = all(v['ci95'][0] > 0 for v in comparisons.values())
    source = selected and all(b[m] < stats[k][m] for k, m in product(
        comparisons, ('centered_delta_mse', 'same_dd_mse')))
    return dict(arms=stats, versus=comparisons, selection=selected, source_screen=source)
