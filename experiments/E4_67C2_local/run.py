"""Label-blind fitting and candidate query. No development targets in inputs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.geometry import check, addresses


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for data in iter(lambda: f.read(2**20), b''):
            h.update(data)
    return h.hexdigest()


def simplex(x):
    s = np.sort(x, axis=1)[:, ::-1]
    tau = (s.cumsum(1)-1)/np.arange(1, x.shape[1]+1)
    result = np.maximum(0., x-tau.max(1, keepdims=True))
    check(np.allclose(result.sum(1), 1.), 'invalid simplex')
    return result


def shift(x):
    return np.roll(x.reshape(-1, 15, 26, x.shape[1]), 13, axis=2).reshape(x.shape)


def cross(x, w, anchors):
    x = x-w@x
    scale = w @ np.einsum('ij,ij->i', x, x)
    check(scale > 0, 'degenerate')
    return (x @ x[anchors].T) / scale


def ridge(kernel, ids, w, y):
    k = kernel[ids]
    l = np.linalg.cholesky((k+k.T)/2+np.eye(len(ids))*1e-7)
    z = kernel @ np.linalg.inv(l.T)
    z -= w @ z
    train = w > 0
    zw = z[train].T*w[train]
    mu = w[train] @ y
    beta = np.linalg.solve(zw @ z[train]+.01*np.eye(len(ids)), zw @ (y-mu))
    return simplex(z[~train] @ beta+mu)


def query(prob, weights):
    scores = np.einsum('atb,tb->at', weights, prob[:, :80])/4
    peak = scores.max(1)
    loc = np.where(peak > 0, scores.argmax(1), -1)
    return peak, loc


def read(root, file, pin):
    path = root/file
    check(sha(path) == pin, 'input changed')
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def main(out, features, geometry):
    fi, gi = [json.loads((p/'index.json').read_bytes()) for p in (features, geometry)]
    check(fi.keys() == gi.keys() and len(fi) == 51, 'scope')
    train, dev = [[i for i, r in gi.items() if r['split'] == s] for s in ('train', 'dev')]
    check((len(train), len(dev)) == (28, 23), 'split')
    groups = Counter(gi[i]['group'] for i in train)
    check(not set(groups) & {gi[i]['group'] for i in dev}, 'groups')
    x, w, y, projection = {}, [], [], {}
    for i in train+dev:
        f, g = fi[i], gi[i]
        check(f['source'] == g['source'], 'binding')
        obs = read(geometry, i+'.npz', g['sha'])
        check(set(obs) == {'K', 'poses', 'moves', 'R'} | ({'target'} if i in train else set()),
              'input boundary')
        m = f['slots']*390
        weights, camera = addresses(obs['K'], obs['poses'], obs['moves'])
        if i in train:
            w.append(np.full(m, 1/(len(groups)*groups[g['group']]*m)))
            y.append(obs['target'])
        else:
            w.append(np.zeros(m))
            projection[i] = weights
        a = read(features, i+'.npz', f['sha'])
        for key, value in dict(a, R=obs['R'], G=camera).items():
            check(len(value) == m, 'local grid')
            x.setdefault(key, []).append(value)
    w, y = np.concatenate(w), np.vstack(y)
    check(np.isclose(w.sum(), 1) and np.allclose(y.sum(1), 1), 'training')
    ids = np.random.default_rng(4672).choice(len(y), 512, replace=False)
    np.save(out/'anchors.npy', ids)
    mu = w[:len(y)] @ y
    p = {'prior': np.tile(mu, ((w == 0).sum(), 1)),
         'uniform': np.tile(np.r_[np.ones(80)/80, 0., 0.], ((w == 0).sum(), 1))}
    kernels = {}
    for key in sorted(list(x)):
        a = np.vstack(x.pop(key))
        k = cross(a, w, ids)
        p[key] = ridge(k, ids, w, y)
        if key in ('C', 'G', 'P'):
            kernels[key] = k
        if key == 'P':
            kernels['wrong'] = cross(shift(a), w, ids)
        print('fit', key, flush=True)
        del a, k
    c = kernels['C']
    for key in ('P', 'G', 'wrong'):
        k = kernels[key]
        p['C'+key] = ridge((c+k+c*k)/3, ids, w, y)
    p['add'] = ridge((c+kernels['P'])/2, ids, w, y)
    p['shift'] = shift(p['CP'])
    cursor, receipts = 0, {}
    for i in dev:
        weights = projection[i]
        block = slice(cursor, cursor+weights.shape[1])
        cursor = block.stop
        data = {key: a[block] for key, a in p.items()}
        for key, a in list(data.items()):
            data[key+'_score'], data[key+'_loc'] = query(a, weights)
        file = out/(i+'.npz')
        with file.open('xb') as f:
            np.savez(f, **data)
        receipts[i] = sha(file)
    check(cursor == (w == 0).sum(), 'dev')
    index = dict(inputs=[sha(r/'index.json') for r in (features, geometry)], predictions=receipts,
                 methods=list(p), train_cells=len(y), dev_cells=cursor, train_groups=len(groups))
    (out/'index.json').write_text(json.dumps(index))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
