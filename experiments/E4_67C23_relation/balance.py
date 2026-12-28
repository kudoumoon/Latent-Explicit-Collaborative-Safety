"""C23-I2. Replace impossible within-slot winner identity matching by winner counts."""
from pathlib import Path
import sys

import numpy as np

from . import access as a
from .access import b, d, s, dump, digest, require

I1 = '908a5b1133c02021684eba8cff6697be1325e68bc987a191103c80167a2eb44f'


def counts(flags):
    # Hamming of sorted binary vectors equals absolute difference of their counts.
    return np.sort(flags, axis=-1)


def balance(h1, data, state, proof):
    old = data['choices']
    near, h = state[-1], state[2]
    idx, flags = h1['nominated'], data['flags']
    markers = counts(flags)
    new = []
    for i in range(len(idx)):
        result = a.choose(proof[i], idx[i, h1['verified'][i]], markers[i], near[i], h[i])
        if result is not None:
            new.append((i, *result))
    chosen = np.array(new)
    require(len(old) == len(chosen) == 43 and np.array_equal(old[:, 0], chosen[:, 0])
            and np.any(flags, 3).shape == (251, 2, 144), 'support change')
    report = dict(changed=int((old[:, 3:] != chosen[:, 3:]).any(1).sum()))
    for name, selected in [('prior', old), ('counts', chosen)]:
        i, j, k = selected[:, (0, 3, 4)].astype(int).T
        u, v = flags[i, :, j], flags[i, :, k]
        require(not (u & v).any(), 'unique maxima are exclusive')
        delta = abs(u.sum(-1)-v.sum(-1)).sum(-1)
        objective = delta if name == 'counts' else u.sum((1, 2))+v.sum((1, 2))
        require(np.array_equal(selected[:, 1], objective), 'incorrect cost')
        report[name] = dict(equal=int((delta == 0).sum()), mean=float(delta.mean()),
                            proof=u.sum(-1).mean(0).tolist(), control=v.sum(-1).mean(0).tolist())
    require(report['counts']['mean'] <= report['prior']['mean'], 'failed minimization')
    return dict(data, choices=chosen), report


def main(out, previous, old, *args):
    pin = s.check(previous, I1)
    require(pin['script'] == digest(a.__file__) and pin['parent'] == a.H1, 'I registration')
    meta = s.check(old, a.H1)
    h1 = s.read(old, 'traces', meta['traces'], ('rows', 'nominated', 'verified', 'address', 'status'))
    raw, z, w, state = d.inputs(*args)
    data, vectors = a.select(raw, z, state, h1)
    prev = s.read(previous, 'selection', pin['selection'], tuple(data))
    require(all(np.array_equal(data[k], prev[k]) for k in data), 'I exact replay')
    proof = raw['proof'].reshape(-1, 144)[data['rows'][:, 0]]
    matched, details = balance(h1, data, vectors, proof)
    locked = b.save(out, 'selection', matched)
    report, scores = a.audit(b._npz(out/'selection.npz', locked, matched.keys()), h1, raw, z, vectors, w)
    require(report.pop('exact_flags') == details['counts']['equal'], 'counts consistency')
    report['mean_count_distance'] = report.pop('mean_mismatch')
    dump(out/'done.json', dict(parent=I1, script=digest(__file__), selection=locked,
                               scores=b.save(out, 'scores', scores),
                               summary=dump(out/'summary.json', dict(balance=details, **report))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
