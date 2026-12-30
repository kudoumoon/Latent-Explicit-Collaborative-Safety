"""J4. Out-of-fold forecasts, controls for averaging convention, then scoring."""
import json
from pathlib import Path
import sys

import numpy as np

from . import evaluate as ev
from .attribution import changes
from .proof import flips, metrics, contribution, strata, OWNERS
from .owners import states
from .evaluate import digest, check, score, seal, save


def compose(g4, change, delta, support):
    """Keep the original I eligibility. Do not generate new eligibility via edits."""
    result = []
    for key, row in zip([*map(str, ev.SEEDS), 'mean'], [*delta, None], strict=True):
        p = g4[key][1]['native'][0]
        pred = (np.mean([v[0] for v in result], 0) if row is None else
                ev.update(p, change+row))
        result.append((pred, (pred >= .5) | ((p >= .5) & support)))
    return result


def main(out, prep, target, mapped, h5, owners, fit):
    check(digest(prep/'public.npz') == ev.PUBLIC and digest(mapped/'learned.npz') == ev.G4,
          'public identity')
    motion, base, hit = ev.frozen(h5)
    action, support = ev.geometry(prep/'public.npz')
    meta = json.loads((fit/'done.json').read_bytes())
    g = json.loads((mapped/'done.json').read_bytes())
    check(digest(fit/'deltas.npz') == meta['deltas'] and meta['seeds'] == ev.SEEDS
          and meta['mapped'] == digest(mapped/'done.json') and meta['h5'] == ev.UPDATE
          and digest(fit/'fits.json') == meta['fits'], 'J4 fit')
    g4 = ev.forecasts(mapped, g['files'], 'learned', motion, support)
    variants = [*map(str, ev.SEEDS), 'mean']
    results, preds = {}, {}
    for stage in ('center', 'paid'):
        bank = {'I': [g4[k][1][stage] for k in variants]}
        with np.load(fit/'deltas.npz') as x:
            for name in ['zero', *meta['trained'], *meta['edits']]:
                delta = np.zeros((3, 39, 34)) if name == 'zero' else x[stage+'_'+name]
                check(delta.shape == (3, 39, 34) and np.isfinite(delta).all(), 'effect shape')
                bank[name] = compose(g4, motion[stage], delta, support)
        preds[stage] = bank
    private = save(out, 'private.npz', **{
        stage+'__'+name+'__'+key: np.stack([row[i] for row in values])
        for stage, bank in preds.items() for name, values in bank.items()
        for i, key in enumerate(('risk', 'alarm'))})

    check(digest(target) == ev.TARGET and digest(owners/'owners.npz') == OWNERS, 'label identity')
    with np.load(target) as t, np.load(owners/'owners.npz') as z:
        truth = score.labels(t)
        groups = strata(states(z['fixed']) == 'BLOCK', states(z['active']) == 'BLOCK', truth['contact'])
    y, c = truth['y'], truth['contact']
    _, focus, _ = ev.cohorts(truth, base, hit)
    pairs = changes(y, action)
    for stage, bank in preds.items():
        results[stage] = {}
        for name, variants_out in bank.items():
            rows = {}
            for i, (p, alarm) in enumerate(variants_out):
                r = metrics(p, alarm, y, c, action, focus)
                ref = bank['I'][i][1]
                q, same = bank['zero'][i]
                r['vs_I'] = ev.transitions(alarm, ref, y, c)
                r['vs_zero'] = flips(alarm, same, groups)
                r['effect'] = contribution(p, q, pairs)
                r['local_vs_arm'] = flips(bank['local'][i][1], alarm, groups)
                rows[variants[i]] = r
            results[stage][name] = rows
    seal(out, fit=digest(fit/'done.json'), public=ev.PUBLIC, target=ev.TARGET, owners=OWNERS,
         results=results, private=private, extra_depth=dict(center=0, paid=66924),
         note='I = transfer to seed-mean risk. zero = seed-mean transferred risk. '
              'Only the latter isolates the residual under the same aggregation. '
              'Flips = [added, removed] by stratum. All forecasts before label join.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
