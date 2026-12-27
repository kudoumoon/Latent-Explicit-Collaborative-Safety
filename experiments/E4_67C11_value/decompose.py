"""C11-D1a. Decompose the sealed absolute Brier without refitting or rescoring.

Run with OUT D1 D1_PIN B2SCORE B2_PIN. B2 supplies anonymous scene membership
only after checking the entire aligned evaluation table against D1.
"""
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_67C9_motion.metrics import LENGTH, PAIRS
from wms.safemove import require
from .intake import digest, dump
from .ray_extract import _checked
from .risk_train import METHODS


FIELDS = ('brier', 'common', 'history', 'changed', 'unchanged')
HEADS = (*METHODS, 'exchange1', 'exchange2', 'shift_only')


def sealed(folder, pin, name, key):
    require((folder/'exit').read_text().strip() == '0', 'upstream exit '+name)
    receipt = json.loads(_checked(folder/'done.json', pin))
    summary = _checked(folder/'summary.json', receipt['summary'])
    return summary, io.BytesIO(_checked(folder/name, receipt[key]))


def inputs(d1, d1_pin, b2, b2_pin):
    raw, predictions = sealed(d1, d1_pin, 'private.npz', 'predictions')
    _, evaluation = sealed(b2, b2_pin, 'evaluation.npz', 'private')
    report = json.loads(raw)
    with np.load(predictions, allow_pickle=False) as a, np.load(evaluation, allow_pickle=False) as b:
        require(sorted(k[2:] for k in a.files if k.startswith('a_')) == sorted(HEADS)
                and set(report['absolute']) == set(HEADS), 'D1 absolute inventory')
        for k in ('ix', 'y', 'gate'):
            require(a[k].shape == (30, 3, 34) and a[k].dtype == b[k].dtype
                    and np.array_equal(a[k], b[k]), 'D1/B2 alignment '+k)
        ix, y, gate, scene = a['ix'], a['y'], a['gate'], b['scene']
        scores = {k: a['a_'+k] for k in HEADS}
    require(ix.dtype.kind in 'iu' and np.array_equal(np.sort(ix.ravel()), np.arange(ix.size))
            and gate.dtype == bool and np.isin(y, [0, 1, 2]).all(), 'evaluation table')
    require(scene.shape == (30,) and scene.dtype.kind in 'iu'
            and np.array_equal(np.unique(scene), np.arange(22)), 'B2 scene membership')
    require(all(x.shape == y.shape and x.dtype == np.float64 and np.isfinite(x).all()
                for x in scores.values()), 'D1 logits')
    return scores, y, gate, scene, report


def check(actual, expected, reason):
    require(np.allclose(actual, expected, atol=1e-13, rtol=0), reason)


def split(p, y, valid):
    """Numerators per parent and action. Empty sets contribute no cells."""
    m = valid.sum(1)
    error = np.where(valid, p-y, 0.)
    mean = np.divide(error.sum(1), m, out=np.zeros_like(m, dtype=float), where=m > 0)
    common = m*mean**2
    history = np.where(valid, (error-mean[:, None])**2, 0.).sum(1)
    total = (error**2).sum(1)
    i, j = PAIRS.T
    used = valid[:, i] & valid[:, j]
    changed = y[:, i] != y[:, j]
    diff = (error[:, i]-error[:, j])**2

    def contribution(mask):
        numerator = np.where(used & mask, diff, 0.).sum(1)
        return np.divide(numerator, m, out=np.zeros_like(numerator), where=m > 0)

    change, stable = contribution(changed), contribution(~changed)
    check(total, common+history, 'Brier identity')
    check(history, change+stable, 'pair identity')
    return np.stack([total, common, history, change, stable], axis=-1)


def aggregate(parts, m, scene):
    """Pool numerators before dividing within each scene, including for deletions."""
    counts = np.bincount(scene, weights=m.sum(1))[:, None]
    require(len(counts) > 1 and (counts > 0).all(), 'empty scene')
    sums = np.zeros((len(counts), len(FIELDS)))
    np.add.at(sums, scene, parts.sum(1))
    means = sums/counts
    cell = sums.sum(0)/counts.sum()
    equal = means.mean(0)
    leave_cell = (sums.sum(0)-sums)/(counts.sum()-counts)
    leave_scene = (means.sum(0)-means)/(len(counts)-1)
    for totals in (means, cell, equal, leave_cell, leave_scene):
        check(totals[..., 0], totals[..., 1]+totals[..., 2], 'aggregate Brier')
        check(totals[..., 2], totals[..., 3]+totals[..., 4], 'aggregate pairs')
    row = dict(cell=dict(zip(FIELDS, cell.tolist())), scene=dict(zip(FIELDS, equal.tolist())))
    return row, leave_cell, leave_scene


def ranges(values):
    return dict(zip(FIELDS, np.stack([values.min(0), values.max(0)], axis=1).tolist()))


def analyze(scores, y, gate, scene, report):
    valid = gate & (LENGTH > 0) & (y != 2)
    m = valid.sum(1)
    i, j = PAIRS.T
    paired = valid[:, i] & valid[:, j]
    changed = (paired & (y[:, i] != y[:, j])).sum(1)
    unchanged = paired.sum(1)-changed
    require(m.sum() == 2947 and paired.sum() == 2942
            and np.array_equal(paired.sum(1), m*(m-1)//2), 'D1 population')
    counts = dict(cells=int(m.sum()), scenes=len(np.unique(scene)),
                  m=np.bincount(m.ravel(), minlength=4).tolist(),
                  moving_m=np.bincount(m[:, LENGTH > 0].ravel(), minlength=4).tolist(),
                  changed=int(changed.sum()), unchanged=int(unchanged.sum()))
    private = dict(fields=np.array(FIELDS), scene=scene, m=m, changed=changed, unchanged=unchanged)
    methods, comparisons = {}, {}
    for name, logits in scores.items():
        parts = split(expit(logits), y, valid)
        row, _, _ = aggregate(parts, m, scene)
        ref = report['absolute'][name]
        stability = ref['stability']
        require(ref['absolute']['brier_n'] == counts['cells'] and stability['scenes'] == 22
                and all(stability['drift'][k]['n'] == counts[k] for k in ('changed', 'unchanged')),
                'D1 denominators '+name)
        check(row['cell']['brier'], ref['absolute']['dynamic_brier'], 'D1 cell '+name)
        check(row['scene']['brier'], stability['scene_brier'], 'D1 scene '+name)
        # The D1 paired MSE uses a different denominator and no 1/m factor.
        check((m*parts[..., 2]).sum()/(2*paired.sum()), ref['probability']['half_pair_mse'],
              'D1 pair error '+name)
        methods[name] = row
        private['parts_'+name] = parts
    for name in methods:
        if name == 'G_H':
            continue
        key = 'G_H-vs-'+name
        delta = private['parts_G_H']-private['parts_'+name]
        row, by_cell, by_scene = aggregate(delta, m, scene)
        row.update(leave_cell=ranges(by_cell), leave_scene=ranges(by_scene))
        ref = report['comparisons'][key]['absolute']
        check(row['cell']['brier'], ref['brier_delta'], 'D1 cell delta '+key)
        check(row['scene']['brier'], ref['scene_delta'], 'D1 scene delta '+key)
        check(row['leave_scene']['brier'], ref['leave'], 'D1 leave '+key)
        comparisons[key] = row
        private['leave_cell_'+key] = by_cell
        private['leave_scene_'+key] = by_scene
    return dict(counts=counts, methods=methods, comparisons=comparisons), private


def main(out, d1, d1_pin, b2, b2_pin):
    summary, data = analyze(*inputs(d1, d1_pin, b2, b2_pin))
    with (out/'private.npz').open('xb') as f:
        np.savez(f, **data)
    dump(out/'done.json', dict(d1=d1_pin, b2=b2_pin, private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    out, d1, d1_pin, b2, b2_pin = sys.argv[1:]
    main(Path(out), Path(d1), d1_pin, Path(b2), b2_pin)
