"""Post-hoc C1 capacity audit. Same panel and regularization. No risk probe selection."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C1_relations.run import (
    center, check, contrast, directions, gram, load, ridge, sha, split, unit_means,
    weights, wrong_order,
)


def maps(c, p, g, shuffled, tr, w):
    delta = np.eye(len(tr))[:, tr]
    def mix(x, z):
        return (c+x+center(z, tr, w))/3
    return dict(CP=(c+p)/2, scaled=(c+p)/3, aligned=mix(p, c*p), squareC=mix(p, c*c), squareP=mix(p, p*p),
                explicitProduct=mix(p, c*g), explicit=mix(g, c*g), allWrong=mix(shuffled, c*shuffled),
                interactionWrong=mix(p, c*shuffled), identity=mix(p, delta))


def main(out, folder, obs, prior):
    check(sha(prior/'relation.npz') == '4d9718bc805f6090bf34d7b4a0fc8d7a6fe2a8d2592caa9539e32c31317b52ab',
          'original scores')
    _, rows, _, raw = load(folder, obs)
    group, tr = split(rows)
    dev = ~tr
    n = np.array([r['n'] for r in rows])
    w = weights(group[tr])
    ix = np.arange(len(n))
    ix[tr] = np.flatnonzero(tr)[wrong_order(group[tr], n[tr])]
    c, p, g, shuf = [gram(x, tr, w) for x in (raw['C'], raw['P'], raw['G'], raw['P'][ix])]
    kernels = maps(c, p, g, shuf, tr, w)
    target = raw['H'][dev]
    pred = {k: ridge(v, raw['H'], tr, w)[dev] for k, v in kernels.items()}
    with np.load(prior/'relation.npz', allow_pickle=False) as f:
        check(np.array_equal(target, f['target']) and np.array_equal(group[dev], f['groups']), 'binding')
        check(np.allclose(pred['aligned'], f['interaction'], atol=1.e-11, rtol=0)
              and np.allclose(pred['CP'], f['CP'], atol=1.e-11, rtol=0), 'control drift')
        norm = unit_means(np.square(target-f['mean']).mean(1), group[dev]).mean()
    losses = {k: np.square(target-v).mean(1)/norm for k, v in pred.items()}
    a, b = directions([r for i, r in enumerate(rows) if dev[i]], dev[dev])
    dx = target[a]-target[b]
    check((np.sum(dx**2, axis=1) > 0).all(), "zero F1 contrast")
    result = {}
    for name, values in losses.items():
        similarity = np.sum((pred[name][a]-pred[name][b])*dx, axis=1)/np.sum(dx**2, axis=1)
        kernel = kernels[name][tr]
        wk = kernel*np.sqrt(w[:, None]*w[None, :])
        ev = np.linalg.eigvalsh(wk)
        check(ev.min() >= -1.e-10, 'kernel')
        result[name] = dict(normalized=float(unit_means(values, group[dev]).mean()),
                            dof=float(np.sum(ev/(ev+.01))), f1=similarity.tolist(),
                            gain_of_aligned=contrast(losses, group[dev], name, 'aligned'))
    with (out/'control_rows.npz').open('xb') as f:
        np.savez(f, target=target, groups=group[dev], normalizer=norm, **pred)
    (out/'controls.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
