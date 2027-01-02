"""C9/C10 trusted manager. Only anonymous one-action arrays cross the worker boundary."""
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .profile import Profile, MODES, features
from .core import require


def verify(path, pin):
    b = path.read_bytes()
    require(sha256(b).hexdigest() == pin, path.name)
    return b


def archive(file, pin):
    with np.load(io.BytesIO(verify(file, pin))) as f:
        return dict(f)


def diverse(m, k):
    def run(dir_, job):
        base = Path((dir_/job/'run').read_text().strip())
        require((base/'exit').read_text().strip() == '0', 'parent failed')
        return base

    base = run(m, 'm68expand1')/'data'
    meta = json.loads(verify(base/'done.json',
        '344195ac317ed5209e3b100030a339b5828d47a7de1e9019ee0c0f4f67910249'))
    x = archive(base/'public.npz', meta['public'])
    raw = json.loads(verify(base/'private.json', meta['private']))['rows']
    y = archive(base/'targets.npz', meta['targets'])
    plans = archive(base/'plans.npz', meta['plans'])
    f = archive(run(m, 'm68group1')/'partition.npz',
        '7877ded5105489f3f65adcf9c664480e8191d9bf22d12435b91aace13ab5c81d')['fold']
    require(len(raw) == len(f) == 195 and len(np.unique(y['component'])) == 35
            and set(f) == set(range(4)), 'census')
    for field in ('scene', 'event', 'asset', 'parent', 'raw_group'):
        grouped = {}
        for row, fold in zip(raw, f, strict=True):
            require(row['split'] == 'train' and grouped.setdefault(row[field], fold) == fold,
                    'cross-fold ' + field)
    v3 = run(k, 'e469orig1')
    pin = json.loads(verify(v3/'v3_seal.json',
        '6af3de0c0dcb88fd44285c35cb32aa00202766a005e3af84122e1e1a9d45471f'))
    x['up'] = np.array([json.loads(verify(v3/f'{i:03}.json', h))['calibration']['up']
                        for i, h in enumerate(pin['files'])])
    x.update(path=plans['request_cv'][..., :3, 3], times=plans['t_s'],
             clock=np.tile(np.arange(13)/12, (195, 1)))
    require(np.allclose(x['path'][:, :, -1], x['action']) and
            np.all(plans['duration_s'] == 1.), 'proposal bank')
    return x, y['y'].astype(int), f


def build(x):
    parts = []
    for h, paths in enumerate(x['path']):
        bank = Profile(*(x[name][h] for name in ('z', 'k', 'pose', 'up', 'times')))
        parts.append([bank.read(path, x['clock'][h]) for path in paths])
    return {mode: np.array([[features(row, mode) for row in history] for history in parts])
            for mode in MODES}, np.array([[row[1][:, 0].min() for row in hist] for hist in parts])


def worker(folder, entry='reader.learn_profile'):
    require(entry in ('reader.learn_profile', 'reader.time_pair', 'reader.uniform', 'reader.interaction'), 'entry')
    env = Path(sys.executable).parents[1]
    package = Path(__file__).resolve().parent
    require((env/'bin/python').exists(), 'environment')
    args = ['bwrap', '--unshare-net', '--unshare-pid', '--ro-bind', '/usr', '/usr',
            '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
            '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp',
            '--ro-bind', str(env), '/env', '--ro-bind', str(package), '/reader',
            '--ro-bind', str(folder/'data.npz'), '/data.npz',
            '--bind', str(folder/'model'), '/out', '--chdir', '/tmp', '--clearenv',
            '--setenv', 'PYTHONPATH', '/', '--setenv', 'HOME', '/tmp',
            '--setenv', 'OPENBLAS_NUM_THREADS', '1', '--setenv', 'OMP_NUM_THREADS', '1',
            '--setenv', 'MKL_NUM_THREADS', '1', '--setenv', 'PYTHONHASHSEED', '0',
            '--', '/env/bin/python', '-B', '-m', entry, '/data.npz', '/out']
    subprocess.run(args, check=True)


def fit(out, x, y, folds):
    xs, min_gap = build(x)
    require(min_gap.shape == y.shape and len(folds) == len(y), 'bank size')
    rng = np.random.default_rng(6909)
    scores = {m: np.full(y.size, np.nan) for m in MODES}
    for index, fold in enumerate(np.unique(folds)):
        folder = out/f'fold{index}'
        (folder/'model').mkdir(parents=True)
        test = np.repeat(folds == fold, y.shape[1])
        train_ids = rng.permutation(np.flatnonzero(~test))
        ids = rng.permutation(np.flatnonzero(test))
        data = {'y': y.ravel()[train_ids]}
        for m, a in xs.items():
            values = a.reshape(y.size, -1)
            data['train_'+m] = values[train_ids]
            data['query_'+m] = values[ids]
        with (folder/'data.npz').open('xb') as stream:
            np.savez(stream, **data)
        print('training', index, len(train_ids), 'scoring', len(ids), flush=True)
        worker(folder)
        with np.load(folder/'model/scores.npz') as pred:
            for m in MODES:
                scores[m][ids] = pred[m]
    require(all(np.isfinite(a).all() for a in scores.values()), 'incomplete folds')
    with (out/'sealed.npz').open('xb') as stream:
        np.savez(stream, **{k: v.reshape(y.shape) for k, v in scores.items()},
                 min_gap=min_gap, fold=folds)
    print('predictions', sha256((out/'sealed.npz').read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    out, m, k = map(Path, sys.argv[1:])
    fit(out, *diverse(m, k))
