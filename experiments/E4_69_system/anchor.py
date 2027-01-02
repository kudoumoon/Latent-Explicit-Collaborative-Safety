"""C23. Estimate one common offset per observed history without seeing other requests."""
import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .core import require

ORIGINAL = ('uniform_single', 'uniform_pair')
SHIFT = ('stationary', 'anchored', 'shuffled')
MODES = ORIGINAL + SHIFT


def origin(x):
    """Each query holds nine observed fields at thirteen trajectory nodes."""
    require(x.shape[1:] == (9, 13, 2) and np.isfinite(x).all(), 'trajectory field')
    return x[:, :, 0].reshape(len(x), 18)


def logits(model, x):
    head, center = model
    return head.decision_function(x.reshape(len(x), -1) / 3 - center)


def train_offsets(x, pair):
    require(x.ndim == 5 and x.shape[1:] == (2, 9, 13, 2), 'training pairs')
    hist = origin(x[:, 0])
    require(np.array_equal(hist, origin(x[:, 1])), 'different start')
    target = logits(pair, x.reshape(-1, 9, 13, 2)).reshape(-1, 2).mean(axis=1)
    require(abs(target.mean()) < 1e-10, 'C14 training center')
    shuffled = np.random.default_rng(6909).permutation(target)
    return {name: make_pipeline(StandardScaler(), Ridge(alpha=1., solver='svd')).fit(hist, y)
            for name, y in [('anchored', target), ('shuffled', shuffled)]}


def read(x, models, offsets):
    hist = origin(x)
    result = {name: logits(models[name], x) for name in ORIGINAL}
    raw = result['uniform_pair']
    stationary = np.repeat(x[:, :, :1], 13, axis=2)
    result['stationary'] = raw - logits(models['uniform_pair'], stationary)
    for name, model in offsets.items():
        result[name] = raw - model.predict(hist)
    return result


def isolated():
    models = {m: joblib.load('/' + m + '.joblib') for m in ORIGINAL}
    with np.load('/data.npz') as d:
        train, requests = d['x'], d['q']
    fit = train_offsets(train, models['uniform_pair'])
    values = read(requests, models, fit)
    for row, request in enumerate(requests):
        individual = read(request[None], models, fit)
        for m in MODES:
            require(np.isclose(individual[m][0], values[m][row], atol=1e-11, rtol=0),
                    'query independence')
    joblib.dump(fit, '/out/offset.joblib')
    with open('/out/values.npz', 'xb') as f:
        np.savez(f, **values)


def worker(folder, source):
    env = Path(sys.executable).parents[1]
    package = Path(__file__).resolve().parent
    args = ['bwrap', '--unshare-net', '--unshare-pid', '--ro-bind', '/usr', '/usr',
            '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
            '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp',
            '--ro-bind', str(env), '/env', '--ro-bind', str(package), '/reader',
            '--ro-bind', str(source/'data.npz'), '/data.npz']
    for name in ORIGINAL:
        f = name + '.joblib'
        args.extend(['--ro-bind', str(source/'model'/f), '/' + f])
    args.extend(['--bind', str(folder), '/out', '--chdir', '/tmp', '--clearenv',
                 '--setenv', 'PYTHONPATH', '/', '--setenv', 'HOME', '/tmp',
                 '--setenv', 'OPENBLAS_NUM_THREADS', '1', '--setenv', 'OMP_NUM_THREADS', '1',
                 '--setenv', 'MKL_NUM_THREADS', '1', '--setenv', 'PYTHONHASHSEED', '0',
                 '--', '/env/bin/python', '-B', '-m', 'reader.anchor', '--worker'])
    subprocess.run(args, check=True)


def details(z, base, y):
    require(z.shape == base.shape == y.shape and y.shape[1] == 2 and
            np.all(y.sum(axis=1) == 1), 'paired scoring')
    old, new = expit(base) >= .5, expit(z) >= .5
    count = {name: dict(add=int((~old & new & mask).sum()),
                        lose=int((old & ~new & mask).sum()))
             for name, mask in [('danger', y), ('free', ~y)]}
    center = z.mean(axis=1)
    count.update(pairs=len(y), both_correct=int((new == y).all(axis=1).sum()),
                 bias=float(center.mean()), midpoint_mae=float(abs(center).mean()),
                 midpoint_rms=float(np.sqrt((center**2).mean())),
                 max_gap_change=float(abs(np.diff(z, axis=1)-np.diff(base, axis=1)).max()))
    return count


def run(out, root):
    from .natural_score import run as grade
    from .residential import archive, verify
    prior, raw = root/'e469uniform1', root/'e469natural1'
    pins = {job['job']: job['sha256'] for job in json.loads(
        Path('docs/goal/E4_69/results/c914_jobs.json').read_bytes())}
    pin = pins['e469uniform1']
    old = archive(prior/'sealed.npz', pin['sealed.npz'])
    fold = old['fold']
    require(np.bincount(fold).tolist() == [10, 326], 'C14 locks')
    values = {m: np.full((len(fold), 2), np.nan) for m in MODES}
    rng = np.random.default_rng(6909)
    for j in range(2):
        stem = f'fold{j}'
        source = prior/stem
        dest = out/stem
        dest.mkdir()
        rng.permutation(np.flatnonzero(fold != j))
        ii = rng.permutation(np.flatnonzero(np.repeat(fold == j, 2)))
        for path in ['data.npz'] + [f'model/{name}.joblib' for name in ORIGINAL]:
            verify(source/path, pin[stem + '/' + path])
        worker(dest, source)
        with np.load(dest/'values.npz') as q:
            for name in MODES:
                values[name].ravel()[ii] = q[name]
        with np.load(source/'data.npz') as data:
            starts = np.empty((len(fold)*2, 18))
            starts[ii] = origin(data['q'])
            shared = starts.reshape(-1, 2, 18)[fold == j]
            require(np.array_equal(shared[:, 0], shared[:, 1]), 'different query starts')
    require(all(np.isfinite(z).all() for z in values.values()), 'missing score')
    scores = {name: expit(z) for name, z in values.items()}
    for m in ORIGINAL:
        require(np.allclose(scores[m], old[m], atol=1e-12, rtol=0), 'C14 deviation')
    for m in SHIFT:
        require(np.allclose(np.diff(values[m], axis=1), np.diff(values['uniform_pair'], axis=1),
                            atol=1e-11, rtol=0), 'changed within-history logit gap')
    with (out/'sealed.npz').open('xb') as f:
        np.savez(f, fold=fold, **scores, **{'logit_' + m: z for m, z in values.items()})
    for path in ('manager.json', 'samples.npz'):
        verify(raw/path, pins['e469natural1'][path])
    grade(out, raw, out, MODES)
    with np.load(out/'cases.npz') as cases:
        y = cases['y']
    effects = {}
    for j, split in enumerate(('primary', 'reverse')):
        idx = fold == j
        effects[split] = {m: details(z[idx], values['uniform_pair'][idx], y[idx])
                          for m, z in values.items()}
    with (out/'effects.json').open('x') as f:
        json.dump(effects, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        isolated()
    else:
        run(*map(Path, sys.argv[1:]))
