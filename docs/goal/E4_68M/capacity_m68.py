"""M68 post hoc. Run with expose1, splitroute2 and fullowner1 run folders."""
import json
import sys
from pathlib import Path
import numpy as np
from capacity_m65 import pin


def bounds(w, valid, gate, theta):
    b, alpha = theta[:2]
    if not (alpha > 0. and np.isfinite(w).all() and (w >= 0.).all() and
            (w[~valid] == 0.).all() and (gate >= 0.).all() and (gate <= 1.).all() and
            (gate[~valid] == 0.).all()):
        raise ValueError('invalid support or model')
    def read(c, x):
        return b+alpha*np.log1p(c@x)
    return read(gate, w.min(1)), read(gate, w.max(1)), read(valid, w.max(1))


def main(bank, model, owner):
    pin(bank, 'hy.npy', '91660e0a562ba85c6b99a54eaad654b98ae93cd22c40b55bc3391ca7c1258db3')
    pin(model, 'physical.npz', '4995212ac7d39cfb0efe33bbf4ebfd18374c8f0670f7ba6430835979116190c5')
    pin(owner, 'cases.npz', '21a66224681def5910f9a2bfe0397d7feb46261805984b81d244a0d58f57aec2')
    support = np.load(bank/'hy.npy', mmap_mode='r')
    with np.load(model/'physical.npz') as z, np.load(owner/'cases.npz') as o:
        ids, r, s = z['ids'], z['rows'], z['full']
        if not np.array_equal(ids, o['ids'][r]):
            raise ValueError('order')
        v, c, fold = z['valid'], z['full_gate'], z['fold']
        theta = [z[f'full_theta_{f}'] for f in range(4)]
        lo, hi, cap = np.array([bounds(support[j], v[i], c[i], theta[fold[i]])
                                for i, j in enumerate(z['bank_row'])]).transpose(1, 0, 2)
        if not ((lo <= s+1.e-10).all() and (s <= hi+1.e-10).all() and (hi <= cap+1.e-10).all()):
            raise ValueError('order of bounds')
        a, f, t = [o[k][r] for k in ('active_block', 'fixed_block', 'contact')]
    cases = dict(active=a & ~f, both=a & f, fixed=f & ~a, free=~(a | f | t), contact=t)
    states = [(lo >= 0.), (lo < 0.) & (s >= 0.), (s < 0.) & (hi >= 0.),
              (hi < 0.) & (cap >= 0.), (cap < 0.)]
    if not (np.sum(states, axis=0) == 1).all():
        raise ValueError('boundary ambiguity')
    result = {}
    for name, mask in [('f3', r < 39), ('transfer', r >= 39)]:
        result[name] = {k: [int((m & v & mask[:, None]).sum()) for m in states] for k, v in cases.items()}
    result['four'] = [[h, j, *[float(z[ids == h, j].item()) for z in (lo, s, hi, cap)]]
                      for h, j in [(109, 18), (116, 32), (153, 33), (180, 26)]]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
