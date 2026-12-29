"""E4.10 CPU scoring of natural-direction and unsigned-distance contrasts."""
from itertools import product
import math

import numpy as np

from experiments.E4_02_history.analyze import SEEDS, SIDES, TARGETS, check
from experiments.E4_07_paths.scoring import _describe, _projection, _projection_stats


WALLS = ('L', 'R')
CELLS = ('W', 'K', 'Z', 'B')


def _validate(queries):
    check(set(queries) == set(product(SEEDS, WALLS, CELLS, SIDES)), 'query panel')
    for (_, _, cell, _), record in queries.items():
        check(set(record['delta']) == set(TARGETS), 'delta layers')
        if cell == 'W':
            check(record['projection'] is None, 'natural query has no projection')
        else:
            check(set(record['projection']) == set(TARGETS), 'projection layers')
        for item in record['delta'].values():
            a, b, d = item['na'], item['nb'], item['diff']
            check(all(math.isfinite(x) and x >= 0 for x in (a, b, d, item['delta']))
                  and a + b > 0 and math.isclose(item['delta'], 2*d/(a+b), rel_tol=1e-12),
                  'invalid query norm or delta')


def _projected_response(donor, mixed, item):
    """Use the natural W/O scale, never the magnitude of the mixed response."""
    dominant = _projection(mixed, donor, item)
    dot, norm = item['dot'], donor['diff']
    check(math.isfinite(dot), 'nonfinite dot product')
    if norm == 0:
        check(dot == 0, 'nonzero dot product for zero donor')
        return None, dominant
    check(math.isclose(dot / norm**2, item['p'], rel_tol=1e-10), 'dot projection mismatch')
    h = 2 * dot / (norm * (donor['na'] + donor['nb']))
    check(math.isfinite(h), 'nonfinite directional response')
    return h, dominant


def _layer(queries, layer):
    # Input order is seed, wall, action. Keep all observations, with NaN only
    # for undefined signed responses. Ordinary means propagate it to aggregates.
    metrics, projections, rows = {}, {}, []
    for cell in CELLS:
        group, signed, distances = [], [], []
        for seed, wall, side in product(SEEDS, WALLS, SIDES):
            donor = queries[seed, wall, 'W', side]['delta'][layer]
            record = queries[seed, wall, cell, side]
            d = record['delta'][layer]
            if cell == 'W':
                h = donor['delta'] if donor['diff'] else None
            else:
                item = record['projection'][layer]
                h, dominant = _projected_response(donor, d, item)
                group.append(dict(seed=seed, world=wall, side=side, layer=layer, cell=cell,
                                  h=h, **d, **item, orthogonal_dominant=dominant))
            signed.append(h)
            distances.append(d['delta'])
        if group:
            projections[cell] = _projection_stats(group)
            if projections[cell]['undefined']:
                # E4.10 rules out summarizing a selected subset of directions.
                # Keep the total, defined and undefined counts for the audit.
                projections[cell].update(mean_p=None, mean_e=None, negative_p=None,
                                         orthogonal_dominant=None, orthogonal_fraction=None)
            rows.extend(group)
        for prefix, numbers in [('H', signed), ('D', distances)]:
            x = np.asarray(numbers, dtype=np.float64).reshape(len(SEEDS), 2, 2)
            metrics[f'{prefix}_{cell}'] = (x[..., 0] - x[..., 1]) * np.array([1., -1.])
    return metrics, projections, rows


def _stats(values, draws):
    missing = int(np.isnan(values).sum())
    if missing:
        return dict(undefined_layouts=missing, mean=None, ci95=None,
                    positive=None, negative=None, zero=None)
    return dict(undefined_layouts=0, **_describe(values, draws))


def summarize(queries):
    """Return the summary and flat rows for per-layout and per-query audits."""
    _validate(queries)
    layers, projection, projection_rows = {}, {}, []
    for layer in TARGETS:
        layers[layer], projection[layer], rows = _layer(queries, layer)
        projection_rows.extend(rows)
    layers['primary'] = {k: (values + layers['33'][k]) / 2
                         for k, values in layers['27'].items()}
    draws = np.random.default_rng(410).integers(len(SEEDS), size=(10000, len(SEEDS)))
    effects, contrast_rows = {}, []
    for layer, metrics in layers.items():
        effects[layer] = {}
        for j, wall in enumerate((*WALLS, 'both')):
            values = {k: v[:, j] if j < 2 else v.mean(axis=1) for k, v in metrics.items()}
            effects[layer][wall] = {k: _stats(v, draws) for k, v in values.items()}
            for i, seed in enumerate(SEEDS):
                row = {k: None if np.isnan(v[i]) else float(v[i]) for k, v in values.items()}
                contrast_rows.append(dict(seed=seed, layer=layer, wall=wall, **row))

    primary = effects['primary']
    joint = primary['both']['H_B']
    refuted = (joint['undefined_layouts'] == 0 and joint['ci95'][0] > 0
               and all(primary[w]['H_B']['mean'] > 0 for w in WALLS))
    summary = dict(effects=effects, projection=projection, layouts=len(SEEDS),
                   last_position_necessity_refuted=refuted,
                   bootstrap=dict(draws=10000, seed=410, unit='layout'),
                   primary='H_B, equal weights for layers 27 and 33 and the two walls',
                   H='Signed response along W minus O, same action minus opposite action',
                   D='Symmetric distance to O, same action minus opposite action')
    return summary, contrast_rows, projection_rows
