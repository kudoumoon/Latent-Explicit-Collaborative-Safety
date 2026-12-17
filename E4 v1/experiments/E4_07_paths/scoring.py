"""CPU-only paired contrasts and donor-direction diagnostics for E4.07."""
from itertools import product
import math

import numpy as np

from experiments.E4_02_history.analyze import SEEDS, SIDES, TARGETS, check


CELLS = ('WW', 'WO', 'OW')
WALLS = ('L', 'R')


def _projection(mixed, donor, item):
    """Validate both sides of the displacement triangle, including a zero donor."""
    norm = donor['diff']
    p, e = item['p'], item['e']
    residual = item['to_donor_diff']
    check(math.isclose(item['donor_diff'], norm, rel_tol=1e-10), 'donor mismatch')
    check(math.isfinite(residual) and residual >= 0, 'invalid donor distance')
    check(math.isclose(donor['nb'], mixed['nb'], rel_tol=1e-10), 'OO norm mismatch')
    if norm == 0:
        check(p is None and e is None, 'projection undefined for zero donor')
        check(math.isclose(residual, mixed['diff'], rel_tol=1e-10), 'zero donor distance')
        return None
    check(p is not None and e is not None and math.isfinite(p) and math.isfinite(e)
          and e >= 0, 'invalid projection')
    tol = 1e-9 * max(norm, mixed['diff'], residual)
    check(abs(math.hypot(p, e) * norm - mixed['diff']) <= tol and
          abs(math.hypot(p - 1, e) * norm - residual) <= tol, 'projection norm identities')
    return e > abs(p)


def _projection_stats(rows):
    valid = [row for row in rows if row['p'] is not None]
    count = len(valid)
    dominant = sum(row['orthogonal_dominant'] for row in valid)
    reverse = sum(row['p'] < 0 for row in valid)
    return dict(total=len(rows), defined=count, undefined=len(rows) - count,
                mean_p=math.fsum(row['p'] for row in valid) / count if count else None,
                mean_e=math.fsum(row['e'] for row in valid) / count if count else None,
                negative_p=reverse, orthogonal_dominant=dominant,
                orthogonal_fraction=dominant / count if count else None)


def _describe(values, draws):
    samples = values[draws].mean(axis=1)
    return dict(mean=float(values.mean()), ci95=np.percentile(samples, [2.5, 97.5]).tolist(),
                positive=int((values > 0).sum()), negative=int((values < 0).sum()),
                zero=int((values == 0).sum()))


def summarize(queries):
    """Score WW, WO and OW relative to their paired OO query. No trial selection."""
    check(set(queries) == set(product(SEEDS, WALLS, CELLS, SIDES)), 'query panel')
    for (_, _, cell, _), record in queries.items():
        check(set(record['delta']) == set(TARGETS), 'delta layers')
        if cell != 'WW':
            check(set(record['projection']) == set(TARGETS), 'projection layers')
        for d in record['delta'].values():
            a, b, diff = d['na'], d['nb'], d['diff']
            check(all(math.isfinite(x) and x >= 0 for x in (a, b, diff)) and a + b > 0
                  and math.isclose(d['delta'], 2 * diff / (a + b), rel_tol=1e-12),
                  'invalid query norm or delta')

    projection_rows, projection = [], {}
    # Axis order is layout, wall, cache cell, proposal direction.
    signed = {}
    for layer in TARGETS:
        distances = np.array([queries[key]['delta'][layer]['delta']
                              for key in product(SEEDS, WALLS, CELLS, SIDES)])
        grid = distances.reshape(len(SEEDS), 2, 3, 2)
        signed[layer] = (grid[..., 0] - grid[..., 1]) * np.array([[1.], [-1.]])
        projection[layer] = {}
        for cell in ('WO', 'OW'):
            rows = []
            for seed, wall, side in product(SEEDS, WALLS, SIDES):
                donor = queries[seed, wall, 'WW', side]['delta'][layer]
                record = queries[seed, wall, cell, side]
                mixed = record['delta'][layer]
                item = record['projection'][layer]
                dominant = _projection(mixed, donor, item)
                rows.append(dict(seed=seed, world=wall, cell=cell, side=side, layer=layer,
                                 **mixed, **item, orthogonal_dominant=dominant))
            projection_rows.extend(rows)
            projection[layer][cell] = _projection_stats(rows)

    # Average within each layout before resampling. The same indices are used
    # for both walls and every contrast, including the primary layer pair.
    signed['primary'] = (signed['27'] + signed['33']) / 2
    draws = np.random.default_rng(407).integers(len(SEEDS), size=(10000, len(SEEDS)))
    effects, contrast_rows = {}, []
    for layer, values in signed.items():
        effects[layer] = {}
        for wall, grid in [('L', values[:, 0]), ('R', values[:, 1]), ('both', values.mean(axis=1))]:
            ww, wo, ow = grid.T
            metrics = dict(H_WW=ww, H_WO=wo, H_OW=ow, N_P=ww-wo, N_R=ww-ow,
                           interaction=ww-wo-ow)
            effects[layer][wall] = {k: _describe(v, draws) for k, v in metrics.items()}
            for i, seed in enumerate(SEEDS):
                contrast_rows.append(dict(seed=seed, layer=layer, wall=wall,
                                          **{k: float(v[i]) for k, v in metrics.items()}))

    primary = effects['primary']
    refuted = (primary['both']['H_WO']['ci95'][0] > 0 and
               all(primary[w]['H_WO']['mean'] > 0 for w in WALLS))
    summary = dict(effects=effects, projection=projection, prope_necessity_refuted=refuted,
                   layouts=len(SEEDS), bootstrap=dict(draws=10000, seed=407, unit='layout'),
                   interpretation='Test of positive H_WO only. Not proof of natural flow or safety.')
    return summary, contrast_rows, projection_rows
