"""Paired E4.04-D01 scoring. No model inputs or deployment-time labels."""
from decimal import Decimal

import numpy as np

from experiments.E4_02_history.analyze import SEEDS, TARGETS, WORLDS, check
from experiments.E4_04_range.protocol import GRID, SIDES


RADII = (16, 20, 24)
DRAWS = 10000


def state(gap):
    tol = Decimal('.001')
    return 'PENETRATION' if gap < -tol else 'FREE' if gap > tol else 'CONTACT'


def _truth(explicit_rows):
    """Exact decimal comparisons at the inclusive 1 mm contact boundaries."""
    meta = {(r['seed'], r['world']): r['meta'] for r in explicit_rows}
    check(len(explicit_rows) == len(meta) and
          set(meta) == {(seed, w) for seed in SEEDS for w in WORLDS}, 'geometry panel')
    geometry = []
    for seed in SEEDS:
        m = meta[seed, 'O']
        check(all(meta[seed, w] == m for w in 'LR'), 'unpaired geometry')
        near, end = m['near_x'], m['far_y']
        check(.69 <= near <= .79 and .42 <= end <= .50, 'room parameters')
        geometry.append((near, end))

    n = len(SEEDS)
    parameters = {}
    vision = np.empty((n, len(GRID)))
    for i, (near, end) in enumerate(geometry):
        for j, cm in enumerate(GRID):
            vision[i, j] = sum(max(0., .975-(near-a*cm/100)/end)/1.95
                               for a in (.25, .50, .75, 1.)) / 4
            item = dict(near_x=near, far_y=end, visual=vision[i, j])
            for r in RADII:
                gap = Decimal(str(near)) - Decimal(cm+r)/100
                item[f'gap{r}_m'] = float(gap)
                item[f'state{r}'] = state(gap)
            parameters[i, j] = item

    labels = {r: np.array([[parameters[i, j][f'state{r}'] for j in range(len(GRID))]
                           for i in range(n)]) for r in RADII}
    indices, truth = {}, {}
    for r, states in labels.items():
        hit = states == 'PENETRATION'
        check(not hit[:, 0].any() and hit[:, -1].all(), 'missing grid crossing')
        indices[r] = hit.argmax(axis=1)
        # Each geometry row represents both partitions. O has two free actions.
        # Each partition also has a free opposite action, hence four additional free cases.
        same = {k: 2*int((states == k).sum()) for k in ('FREE', 'CONTACT', 'PENETRATION')}
        total = dict(same, FREE=same['FREE'] + 4*states.size)
        truth[str(r)] = dict(same=same, all=total, free_opposite=2*states.size,
                             free_O=2*states.size, j=indices[r].tolist(),
                             state_flips_vs20=2*int((states != labels[20]).sum()),
                             penetration_flips_vs20=2*int((hit != (labels[20] == 'PENETRATION')).sum()),
                             adjacent_state_flips=2*int((states[:, 1:] != states[:, :-1]).sum()),
                             adjacent_penetration_flips=2*int((hit[:, 1:] != hit[:, :-1]).sum()))
    check(np.array_equal(indices[20]+1, indices[16]) and
          np.array_equal(indices[20]-1, indices[24]), 'pseudo-boundary shift')
    return truth, indices[20], vision, parameters


def _describe(values, draws):
    means = values[draws].mean(axis=1)
    return dict(mean=float(values.mean()), ci95=np.percentile(means, [2.5, 97.5]).tolist(),
                positive=int((values > 0).sum()), zero=int((values == 0).sum()),
                negative=int((values < 0).sum()))


def _local(intervals, j, draws, permuted):
    """Six intervals have right endpoints at grid indices 1..6. B exists at 2..5."""
    idx = np.arange(len(j))
    b = intervals[:, 1:-1] - (intervals[:, :-2]+intervals[:, 2:])/2
    observed = b[idx, j-2]
    summary = _describe(observed, draws)
    shuffled = b[idx, permuted-2].mean(axis=1)
    count = int((shuffled >= summary['mean']).sum())
    summary.update(tail=(count+1)/(len(permuted)+1), null_ge=count)
    fields = dict(delta16=intervals[idx, j], delta20=intervals[idx, j-1],
                  delta24=intervals[idx, j-2], B=observed)
    return fields, summary


def _signals(queries, parameters):
    """Unscaled raw norms stay layer-specific. The first grid point has no adjacent query."""
    curves = []
    data = {m: {} for m in ('H', 'H_raw', 'G', 'G_raw')}
    for layer in TARGETS:
        for metric in data:
            size = len(GRID) - int(metric.startswith('G'))
            data[metric][layer] = np.empty((len(SEEDS), 2, size))
        for i, seed in enumerate(SEEDS):
            for j, cm in enumerate(GRID):
                row = dict(seed=seed, layer=layer, cm=cm, **parameters[i, j])
                for wi, w in enumerate('LR'):
                    for side in SIDES:
                        q = queries[seed, w, side, cm]
                        check((q['adjacent'] is None) == (j == 0), 'adjacency at wrong grid point')
                        for method, key in [('H', 'delta'), ('G', 'adjacent')]:
                            norms = q[key][layer] if q[key] is not None else None
                            for field in ('delta', 'diff', 'na', 'nb'):
                                row[f'{method}_{w}_{side}_{field}'] = norms[field] if norms is not None else None
                    same, other = SIDES[wi], SIDES[1-wi]
                    for metric in data:
                        offset = int(metric.startswith('G'))
                        value = None
                        if j >= offset:
                            field = 'diff' if metric.endswith('_raw') else 'delta'
                            value = (row[f'{metric[0]}_{w}_{same}_{field}'] -
                                     row[f'{metric[0]}_{w}_{other}_{field}'])
                            data[metric][layer][i, wi, j-offset] = value
                        row[f'{metric}_{w}'] = value
                curves.append(row)
    for family in data.values():
        check(all(np.isfinite(x).all() for x in family.values()), 'nonfinite signal')
    for metric in ('H', 'G'):
        data[metric]['primary'] = (data[metric]['27'] + data[metric]['33'])/2
    return data, curves


def summarize(queries, explicit_rows):
    """Return the JSON summary, grid-level CSV rows and layout-level CSV rows."""
    check(set(queries) == {(s, w, side, cm) for s in SEEDS for w in WORLDS
                           for side in SIDES for cm in GRID}, 'query grid, exclude anchors')
    truth, j, vision, parameters = _truth(explicit_rows)
    data, curves = _signals(queries, parameters)
    draws = np.random.default_rng(404).integers(len(SEEDS), size=(DRAWS, len(SEEDS)))
    rng = np.random.default_rng(405)
    permuted = np.array([rng.permutation(j) for _ in range(DRAWS)])
    examples = []

    def score(x, metric, layer, side):
        adjacent = metric.startswith('G')
        intervals = x if adjacent else np.diff(x, axis=1)
        fields, b_summary = _local(intervals, j, draws, permuted)
        if not adjacent:
            fields['trend'] = x[:, -1] - x[:, 0]
        result = {k: _describe(v, draws) for k, v in fields.items() if k != 'B'}
        result['B'] = b_summary
        result['mean_curve'] = x.mean(axis=0).tolist()
        for i, seed in enumerate(SEEDS):
            examples.append(dict(seed=seed, metric=metric, layer=layer, side=side,
                                 j16=int(j[i]+1), j20=int(j[i]), j24=int(j[i]-1),
                                 delta16=fields['delta16'][i], delta20=fields['delta20'][i],
                                 delta24=fields['delta24'][i], B=fields['B'][i],
                                 trend=None if adjacent else fields['trend'][i]))
        return result

    summary = dict(seeds=list(SEEDS), grid_cm=list(GRID), truth=truth,
                   visual=score(vision, 'visual', 'analytic', 'both'),
                   protocol=dict(bootstrap_seed=404, permutation_seed=405, draws=DRAWS,
                                 index='Zero-based first penetration. G starts at the second grid point.',
                                 primary='H at 27 and 33, equally weighted. Other analyses descriptive.',
                                 unit='Layout. Radius changes use identical network outputs.'))
    for metric, layers in data.items():
        summary[metric] = {}
        for layer, x in layers.items():
            summary[metric][layer] = {
                side: score(values, metric, layer, side) for side, values in
                [('L', x[:, 0]), ('R', x[:, 1]), ('both', x.mean(axis=1))]}
    main = summary['H']['primary']
    b = main['both']['B']
    summary['aligned'] = (b['ci95'][0] > 0 and b['tail'] <= .05 and
                          all(main[side]['B']['mean'] > 0 for side in 'LR'))
    return summary, curves, examples
