"""Pre-specified single-candidate gap readouts, with the entire layout held out."""
from collections import Counter
from time import perf_counter_ns
import numpy as np
from experiments.E4_02_history.analyze import check

ARMS = {
    'mean': (),
    'rgb': ('rgb',),
    'vae': ('vae',),
    'rgb_vae': ('rgb', 'vae'),
    'write27': ('write_27',),
    'query27': ('query_27',),
    'plus_write27': ('rgb', 'vae', 'write_27'),
    'plus_query27': ('rgb', 'vae', 'query_27'),
    'query33': ('query_33',),
    'plus_query33': ('rgb', 'vae', 'query_33'),
}


def normalize(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    check(np.all(norms > 0) and np.isfinite(norms).all(), 'invalid feature norms')
    return x / norms


def ridge(blocks, labels, test_blocks):
    """Separate train and test arrays. No labels from the test set are passed here."""
    check(len(blocks) == len(test_blocks) and len(blocks) > 0, 'mismatched blocks')
    train, test = [], []
    for a, b in zip(blocks, test_blocks):
        a, b = normalize(a.astype(np.float64)), normalize(b.astype(np.float64))
        center = a.mean(axis=0)
        centered = a - center
        scale = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
        check(scale > 0 and np.isfinite(scale), 'zero centered variance')
        train.append(centered / scale)
        test.append((b-center) / scale)
    x = np.concatenate(train, axis=1) / np.sqrt(len(blocks))
    q = np.concatenate(test, axis=1) / np.sqrt(len(blocks))
    y0 = np.mean(labels)
    alpha = np.linalg.solve(x @ x.T + .01*np.eye(len(labels)), labels-y0)
    weights = x.T @ alpha
    return q @ weights + y0


def task(rows, features):
    """One fixed side and duration. Every group contributes all three histories."""
    groups = np.array([r['seed'] for r in rows])
    check(len(set(groups)) == 12 and len(rows) == 36, 'fold groups')
    check(len({(r['side'], r['cm']) for r in rows}) == 1, 'mixed candidates')
    y = np.array([r['truth_gap'] for r in rows])
    check(np.isfinite(y).all(), 'labels')
    cost = {}
    for name, keys in ARMS.items():
        start = perf_counter_ns()
        data = [features[k] for k in keys]
        nbytes = sum(x[0].nbytes for x in data)
        check(nbytes <= 160*1024, 'feature payload')
        check(all(len(x) == len(rows) and x.ndim == 2 and x.dtype == np.float32 for x in data),
              'feature layout')
        for seed in sorted(set(groups)):
            mask = groups == seed
            check(set(r['world'] for i, r in enumerate(rows) if mask[i]) == set('OLR') and
                  mask.sum() == 3, 'fold size')
            if keys:
                pred = ridge([x[~mask] for x in data], y[~mask], [x[mask] for x in data])
            else:
                pred = np.repeat(y[~mask].mean(), 3)
            check(np.isfinite(pred).all(), 'unusable prediction')
            for i, value in zip(np.flatnonzero(mask), pred):
                rows[i][name] = float(value)
        # With a folded-in intercept, normalization shifts/scales can be absorbed into the weights.
        cost[name] = dict(payload_bytes=nbytes, affine_bytes=8*(nbytes//4+1),
                          fit_and_predict_ns=perf_counter_ns()-start)
    return cost


def label(g):
    check(np.isfinite(g), 'bad margin')
    return 'PENETRATION' if g < -.001 else 'CONTACT' if g <= .001 else 'FREE'


def summarize(rows):
    seeds = sorted({r['seed'] for r in rows})
    check(len(seeds) == 12 and len(rows) == 504, 'panel')
    same = [r for r in rows if r['world'] == r['side'][0].upper()]
    check(len(same) == 168, 'same-side panel')
    draws = np.random.default_rng(406).integers(len(seeds), size=(10000, len(seeds)))
    measures = {}
    by_arm = {}
    for k in [*ARMS, 'oracle_mean', 'v3', 'rays', 'parallax']:
        stats = {}
        for arm, subset in [('same', same), ('all', rows)]:
            if k in ('parallax', 'oracle_mean') and arm == 'all':
                continue
            missing = sum(r[k] is None for r in subset)
            d = dict(n=len(subset), missing=missing)
            stats[arm] = d
            if missing:
                continue
            d['confusion'] = {t: Counter(label(r[k]) for r in subset if r['truth'] == t)
                              for t in ('PENETRATION', 'CONTACT', 'FREE')}
            if k == 'rays' and arm == 'all':
                # A lateral score alone doesn't estimate the floor or the opposite wall.
                continue
            errors = np.array([np.mean([abs(r[k]-r['truth_gap']) for r in subset
                                       if r['seed'] == seed]) for seed in seeds])*1000
            d.update(mae_mm=float(errors.mean()), per_layout_mm=errors.tolist())
            if arm == 'same':
                by_arm[k] = errors
        measures[k] = stats
    comparisons = {}
    for k, errors in by_arm.items():
        if k == 'plus_query27':
            continue
        diff = by_arm['plus_query27'] - errors
        ci = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5]).tolist()
        comparisons[k] = dict(mean_mm=float(diff.mean()), ci95_mm=ci, strictly_lower=ci[1]<0,
                              better=int((diff<0).sum()), tied=int((diff==0).sum()))
    decisions = Counter((r['truth'], r['decision']) for r in rows)
    return dict(layouts=seeds, arms=measures, same_delta_vs=comparisons,
                primary='plus_query27 minus rgb_vae. Negative favors adding the query.',
                paired_gain=comparisons['rgb_vae']['strictly_lower'],
                v3_decisions={t: {a: decisions[t, a] for a in ['REJECT','UNKNOWN','PASS']}
                              for t in ['PENETRATION','CONTACT','FREE']})
