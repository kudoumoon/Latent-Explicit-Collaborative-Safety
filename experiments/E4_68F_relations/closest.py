"""Post hoc action geometry negative control. Does not authorize collision or passage."""
import json
from pathlib import Path
import sys

import numpy as np

from .relook import motion_basis, rays, swept_distance, RADIUS
from .score import check, comparisons, digest


def geometry(z, valid, k, action):
    y, x = np.divmod(np.arange(1560), 52)
    results = []
    for h, a in enumerate(action):
        basis = motion_basis(a)
        ray = rays(12*x+6, 12*y+6, k[h], basis)
        ok = valid[h, -1].ravel()
        check(ok.any(), 'no observed centre')
        points = ray[ok] * z[h, -1].reshape(-1, 1)[ok]
        results.append(swept_distance(points, a @ basis).min(1))
    dist = np.array(results)
    check(np.array_equal(dist, np.repeat(dist[::3], 3, 0)), 'last frames')
    return (.199-dist)/RADIUS


def calibrate(x, y):
    """Fold-specific logistic regression with unit L2 on slope, free intercept."""
    design = np.column_stack((np.ones(x.size), x.ravel()))
    beta = np.zeros(2)
    penalty = np.diag([0., 1.])
    for _ in range(32):
        p = np.exp(-np.logaddexp(0., -design @ beta))
        grad = design.T @ (p-y.ravel()) + penalty @ beta
        hess = (design.T * (p*(1.-p))) @ design + penalty
        beta -= np.linalg.solve(hess, grad)
        if abs(grad).max() < 1.e-9:
            return beta
    raise ValueError('logistic regression failed to converge')


def add(scores, g):
    check((scores > 0).all() and (scores < 1).all(), 'saturated risk')
    logits = np.log(scores)-np.log1p(-scores)
    return logits+g, logits+g.mean(1, keepdims=True)


def measure(logit, bank, y, contact):
    p = np.exp(-np.logaddexp(0., -logit))
    alert = logit > 0
    check(not (logit == 0).any(), 'exact threshold tie')
    metrics = comparisons(bank, y, contact, p)
    return dict(brier=float(np.mean((p-y)**2)), missed=int((y & ~alert).sum()),
                false_free=int((~y & ~contact & alert).sum()), false_contact=int((contact & alert).sum()),
                **metrics)


def main(out, public, targets, *args):
    with np.load(public) as x:
        bank = x['action']
        g = geometry(x['z'], x['valid'], x['k'], bank)
    logits = {'raw': g}
    files = dict(public=digest(public), target=digest(Path(targets)))
    for name, filename in zip(args[::2], args[1::2], strict=True):
        with np.load(filename) as x:
            p = x['risk'].astype(float)
        logits[name+'_g'], logits[name+'_mean'] = add(p, g)
        files[name] = digest(Path(filename))
    with np.load(targets) as t:
        y, contact = t['y'], t['contact']
    coefs = []
    logits['calibrated'] = np.empty_like(g)
    for fold in range(4):
        hold = np.arange(39)//3 % 4 == fold
        beta = calibrate(g[~hold], y[~hold])
        coefs.append(beta.tolist())
        logits['calibrated'][hold] = beta[0] + beta[1]*g[hold]
    with (out/'geometry.npz').open('xb') as f:
        np.savez(f, **logits)
    files['geometry'] = digest(out/'geometry.npz')
    results = {}
    for key, l in logits.items():
        results[key] = dict(all=measure(l, bank, y, contact), parents=[
            measure(l[s], bank[s], y[s], contact[s]) for s in
            (slice(3*j, 3*j+3) for j in range(13))])
    with (out/'done.json').open('x') as f:
        json.dump(dict(files=files, coefficients=coefs, methods=results), f, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:3]), *sys.argv[3:])
