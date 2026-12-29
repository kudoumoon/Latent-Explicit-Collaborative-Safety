"""C10-K. Score frozen single-history writes against action-specific physical observations."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C9_motion.prepare import save, sha
from wms.safemove import require
from .corridor import PREP
from .cross_eval import (PIXELS, LIVE, check_budget, contrast, contrasts, load_addresses,
                         load_truth, pairs, records, replay)
from .specificity import registered


SEEDS = (1051, 2027)
MODES = ('ray', 'rgb', 'Z', 'global_H', 'shift_H', 'H')
MASKS = ('H_only_free', 'H_only_block', 'physical_only_free', 'physical_only_block')


def frozen(fit, pins):
    """Read only sealed nominations. Weights are hashed, never executed."""
    meta = json.loads((fit/'done.json').read_bytes())
    weights = {f'{mode}_{seed}' for mode in MODES for seed in SEEDS}
    stems = weights | {f'replace_{s}' for s in SEEDS} | {'prior'}
    require(meta['prep'] == PREP and meta['seeds'] == list(SEEDS) and meta['steps'] == 5
            and set(meta['weights']) == weights and not (fit/'cancel').exists(), 'K provenance')
    for name in weights:
        require(sha(fit/(name+'.pt')) == meta['weights'][name], 'K weight '+name)
    caches = load_addresses(fit, pins)
    require(set(caches) == {s+'_'+g for s in stems for g in PIXELS}, 'K method coverage')
    for name, x in caches.items():
        check_budget(x, name.rsplit('_', 1)[1], np.ones(90, dtype=bool))
        if name.startswith('prior_'):
            require((x == x[:1]).all(), 'prior changed between histories')
    return caches


def history_ids(ix):
    """A row contains a full action permutation from exactly one C9 history."""
    require(ix.shape == (30, 3, 34) and ix.dtype.kind in 'iu'
            and np.array_equal(np.sort(ix.ravel()), np.arange(3060))
            and (ix//34 == ix[..., :1]//34).all(), 'dispatch')
    return ix[..., 0]//34


def score_input(folder, stage, task):
    pin = registered(folder, stage, task)
    meta = json.loads((folder/'done.json').read_bytes())
    require(sha(folder/'summary.json') == meta['summary'] and
            sha(folder/'cases.npz') == meta['cases'], stage+' score hashes')
    return pin, meta, json.loads((folder/'summary.json').read_bytes())


def measure(points, cache, grid, rows):
    """Every target sees the same addresses but is tested against its own trajectory."""
    check_budget(cache, grid, np.ones(cache.shape[:-1], dtype=bool))
    aligned = np.broadcast_to(cache[..., None, :], (*rows['ix'].shape, cache.shape[-1])).copy()
    aligned[:, :, ~LIVE] = 0
    result, raw = replay(points, aligned, grid, rows['support'], rows['scene'],
                         rows['disjoint'], {k: rows[k] for k in MASKS})
    require((raw['cost'] == 144).all() and not raw['counts'][:, :, ~LIVE].any()
            and np.array_equal(raw['joint'], raw['swapped']), 'shared cache')
    return result, raw


def main(out, fit, cross, reuse, *parts):
    require(len(parts) == 3, 'D partitions')
    pins = [registered(p, 'D', f'cx27part{i}') for i, p in enumerate(parts)]
    caches = frozen(fit, pins)
    fpin, fmeta, f = score_input(cross, 'F', 'cx27crossscore2')
    jpin, jmeta, j = score_input(reuse, 'J', 'cx27reuse1')
    require(fmeta['parts'] == pins and fmeta['prep'] == PREP and
            jmeta['cross'] == j['native'] == fpin, 'D F J provenance')
    with np.load(cross/'cases.npz', allow_pickle=False) as data:
        rows = {k: data[k] for k in ('ix', 'scene', 'support', 'disjoint', *MASKS)}
    ids = history_ids(rows['ix'])
    truth = load_truth(records(parts), rows['ix'])
    support, scene = rows['support'], rows['scene']
    pools = {k: int(v.any(-1).sum()) for k, v in truth.items()}
    require(np.array_equal(truth['block'].any(-1), support) and
            pools == f['pools'] == dict(block=342, one=318, four=330) and
            np.array_equal(np.unique(scene), np.arange(22)), 'D coverage')
    u, v, _, separate = dict(pairs(support, truth['block']))['action']
    require(np.array_equal(rows['disjoint'], np.stack([u[separate], v[separate]])) and
            separate.sum() == 202, 'action pairs')
    den = np.bincount(np.broadcast_to(scene[:, None, None], support.shape)[support], minlength=22)
    require(den.tolist() == f['scene_support'] == j['supports'], 'scene denominators')
    report = dict(commands=2970, stops=90, pixels_per_history=144, pools=pools, disjoint=202,
                  scene_support=den.tolist(), strata=f['strata'], contrast_columns=f['contrast_columns'],
                  methods={}, versus_J={})
    arrays = dict(rows)
    hits = {}
    with np.load(reuse/'cases.npz', allow_pickle=False) as baseline:
        for field in ('ix', 'scene', 'support', 'disjoint'):
            require(np.array_equal(rows[field], baseline[field]), 'J alignment '+field)
        for name, x in sorted(caches.items()):
            grid = name.rsplit('_', 1)[1]
            base, ref = measure(truth[grid], baseline['cache_'+name], grid, rows)
            require(all(v == j['methods'][name][k] for k, v in base.items()) and
                    np.array_equal(ref['counts'], baseline['counts_'+name]), 'J replay '+name)
            cache = x[ids]
            result, raw = measure(truth[grid], cache, grid, rows)
            hits[name] = raw['counts'] > 0
            report['methods'][name] = result
            report['versus_J'][name] = contrast(result, base, hits[name], ref['counts'] > 0, den)
            arrays['cache_'+name] = cache
            arrays.update({k+'_'+name: a for k, a in raw.items()})
            print(name, result['hits'], base['hits'], flush=True)
    report['contrasts'] = contrasts(report['methods'], hits, den)
    with (out/'cases.npz').open('xb') as fp:
        np.savez_compressed(fp, **arrays)
    save(out/'summary.json', report)
    save(out/'done.json', dict(cases=sha(out/'cases.npz'), summary=sha(out/'summary.json'),
                              fit=sha(fit/'done.json'), cross=fpin, reuse=jpin,
                              parts=pins, prep=PREP))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
