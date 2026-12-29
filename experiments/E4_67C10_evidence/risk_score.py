"""C10-B independent score process. All frozen predictions precede dev lookup."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_67C9_motion.metrics import evaluate, LENGTH, PAIRS, PERM
from experiments.E4_67C9_motion.physical import verify_input
from experiments.E4_67C9_motion.prepare import save, sha
from experiments.E4_67C9_motion.score import absolute, dispatch, paired, read_scores
from wms.safemove import require
from wms.smb import Development


def errors(s, y, gate):
    """Unfiltered paired residuals including histories with no change."""
    valid = (LENGTH > 0) & gate & (y != 2)
    p = expit(s)
    e = p-y
    i, j = PAIRS.T
    present = valid[:, i] & valid[:, j]
    d = e[:, i]-e[:, j]
    same = np.triu(LENGTH[:, None] == LENGTH, 1)
    keep = same & present[..., None] & present[..., None, :]
    d2 = (d[..., None]-d[..., None, :])[keep]
    require(present.any() and keep.any(), 'missing paired comparisons')
    # Unweighted Brier over the same fixed cells under all six whole-row exchanges.
    perm = [float(((p[:, order]-y)[valid]**2).mean()) for order in PERM]
    bins = np.minimum((p[valid]*10).astype(int), 9)
    calibration = []
    for b in range(10):
        sel = bins == b
        calibration.append(dict(n=int(sel.sum()), positive=int(y[valid][sel].sum()),
                                forecast=float(p[valid][sel].sum())))
    return dict(pairs=int(present.sum()), rectangles=int(keep.sum()),
                half_pair_mse=float((d[present]**2).mean()/2),
                quarter_rectangle_mse=float((d2**2).mean()/4), permutation_brier=perm,
                deranged_brier=float(np.mean([r for r, o in zip(perm, PERM)
                                              if np.all(o != np.arange(3))])),
                mean_risk=float(p[valid].mean()), bins=calibration)


def score(s, y, gate, scenes):
    result = evaluate(s, y, gate, scenes)
    sizes = [result[k]['n']['pairs'] for k in
             ('main', 'a0', 'reverse', 'reverse_a0_free', 'reverse_mirror', 'a0_reverse')]
    require(sizes == [59, 56, 8, 3, 4, 7] and result['main']['n']['rectangles'] == 415,
            'C9 denominators')
    result['absolute'] = absolute(s, y, gate, False)
    result['probability'] = errors(s, y, gate)
    require(result['absolute']['brier_n'] == 2947
            and result['absolute']['dynamic_brier'] == result['probability']['permutation_brier'][0],
            'probability population')
    return result


def transition(a, b, y, gate, scenes):
    """Pair a (new) vs b (comparator). Report both changed alarm directions."""
    valid = (LENGTH > 0) & gate & (y != 2)
    pa, pb = expit(a), expit(b)
    outcome = {}
    for k, mask in [('dynamic', valid & (y == 1)), ('free', valid & (y == 0)),
                    ('contact', (LENGTH > 0) & (y == 2))]:
        outcome[k] = dict(added=int((mask & (a >= 0) & (b < 0)).sum()),
                          dropped=int((mask & (a < 0) & (b >= 0)).sum()))
    # Brier(a)-Brier(b) = E[(a-b)^2 + 2(a-b)(b-y)] on the probability scale.
    d = pa-pb
    delta = d*d+2*d*(pb-y)
    require(np.allclose(delta[valid], ((pa-y)**2-(pb-y)**2)[valid]), 'increment identity')
    def average(x):
        return float(x[valid].mean())
    ids = np.asarray(scenes)
    values = np.asarray([delta[ids == s][valid[ids == s]].mean() for s in dict.fromkeys(scenes)])
    require(np.isfinite(values).all() and len(values) > 1, 'scene Brier')
    rng = np.random.default_rng(90453)
    sample = rng.integers(len(values), size=(10000, len(values)))
    leave = (values.sum()-values)/(len(values)-1)
    return dict(changes=outcome, brier_delta=average(delta), mean_square_increment=average(d*d),
                cross_term=average(2*d*(pb-y)), scene_delta=float(values.mean()),
                scene_ci=np.quantile(values[sample].mean(1), [.025, .975]).tolist(),
                leave=[float(leave.min()), float(leave.max())], improved=int((values < 0).sum()),
                worse=int((values > 0).sum()), by_scene=values.tolist())


def brief(detail):
    return dict(absolute=detail['absolute'], probability=detail['probability'],
                **{k: {v: f[v] for v in ('n', 'rate', 'counts')} for k, f in detail.items()
                   if k not in ('absolute', 'probability')})


def main(data, prep, out, trained):
    info = verify_input(prep)
    frozen = read_scores(trained, info, 'C10B')
    meta = json.loads((trained/'done.json').read_bytes())
    seeds = [453, 6761, 1009]
    methods = ('last', 'physical', 'template', 'global', 'shift', 'Z', 'raw', 'motion',
               'H', 'H_replace')
    heads = [f'{m}_{o}' for m in methods for o in ('brier', 'paired')]
    require(meta['seeds'] == seeds and meta['steps'] == 150 and meta['supervised'] == 7517
            and sha(trained/'curves.npz') == meta['curves']
            and set(frozen) == {f'{h}_{s}' for h in heads for s in seeds}
            and all(x.shape == (90, 34) and x.dtype == np.float64
                    and np.isfinite(x).all() for x in frozen.values()), 'prediction set')
    ix, y, gate, scenes = dispatch(Development(data, split='dev'), prep)
    scores = {k: x.ravel()[ix] for k, x in frozen.items()}
    for h in heads:
        scores[h] = np.mean([scores[f'{h}_{s}'] for s in seeds], axis=0)
    reports = {}
    for name, s in scores.items():
        if name.startswith('last_'):
            require(np.max(np.ptp(s, axis=1)) < 1e-9, 'same frame drift')
        reports[name] = score(s, y, gate, scenes)
    comparisons = {}
    for h in heads:
        if h != 'H_paired':
            comparisons['H_paired-'+h] = ('H_paired', h)
    for m in methods:
        comparisons[m+'_paired-'+m+'_brier'] = (m+'_paired', m+'_brier')
    contrasts = {}
    for k, (a, b) in comparisons.items():
        contrasts[k] = dict(rectangles=paired(reports[a], reports[b]),
                            probability=transition(scores[a], scores[b], y, gate, scenes))
    summary = dict(training={k: meta[k] for k in ('seeds', 'steps', 'supervised',
                                                 'pairs', 'rectangles')},
                   heads={h: brief(reports[h]) for h in heads}, contrasts=contrasts,
                   individual={k: dict(absolute=v['absolute'], main=v['main']['rate'],
                                       probability=v['probability'])
                               for k, v in reports.items() if k not in heads})
    save(out/'summary.json', summary)
    save(out/'analysis.json', reports)
    # Anonymous group order with all predictions and evaluation rows retained privately.
    with (out/'cases.npz').open('xb') as f:
        np.savez(f, y=y, gate=gate, **scores)
    save(out/'done.json', dict(input=sha(trained/'done.json'), source=info,
                               summary=sha(out/'summary.json'), analysis=sha(out/'analysis.json'),
                               cases=sha(out/'cases.npz')))
    print('scored', len(heads), 'ensembles,', len(frozen), 'individual rows,',
          len(contrasts), 'paired comparisons')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
