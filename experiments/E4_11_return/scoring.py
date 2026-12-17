"""Paired E4.11 contrasts for opposing excursions with a shared return pose."""
from itertools import product

import numpy as np

from experiments.E4_02_history.analyze import SEEDS, TARGETS, WORLDS, check
from experiments.E4_07_paths.scoring import _describe
from .protocol import GRID, SIDES


WALLS = ('L', 'R')
CELLS = tuple(product(WALLS, SIDES))
NAMES = tuple(f'{wall}_{side}' for wall, side in CELLS)


def _groups(values):
    """The four columns are L_left, L_right, R_left, R_right, in that order."""
    groups = dict(zip(NAMES, values.T, strict=True))
    groups.update(toward_first=values[:, [0, 3]].mean(axis=1),
                  toward_second=values[:, [1, 2]].mean(axis=1),
                  L=values[:, :2].mean(axis=1), R=values[:, 2:].mean(axis=1),
                  both=values.mean(axis=1))
    return groups


def summarize(queries):
    """Score the audited O/L/R queries. Each delta already uses its matching O."""
    check(set(queries) == set(product(SEEDS, WORLDS, SIDES, GRID)), 'query panel')
    check(GRID == (62, 18) and SIDES == ('left', 'right'), 'unexpected return protocol')
    draws = np.random.default_rng(411).integers(len(SEEDS), size=(10000, len(SEEDS)))
    effects, rows = {}, []
    for scope in ('delta', 'final'):
        effects[scope] = {}
        for metric in ('delta', 'diff'):
            summaries = {}
            effects[scope][metric] = summaries
            # Axis order is layout, wall/first direction, excursion length
            # toward the wall (long then short). For a wall on the second
            # excursion a SHORT first movement gives the LONG wall approach.
            layers = {}
            for layer in TARGETS:
                grid = np.empty((len(SEEDS), len(CELLS), 2), dtype=np.float64)
                for j, (wall, side) in enumerate(CELLS):
                    order = GRID if wall.lower() == side[0] else GRID[::-1]
                    for i, seed in enumerate(SEEDS):
                        grid[i, j] = [queries[seed, wall, side, cm][scope][layer][metric]
                                      for cm in order]
                check(np.isfinite(grid).all() and (grid >= 0).all(), 'invalid distances')
                layers[layer] = grid
            layers['primary'] = (layers['27'] + layers['33']) / 2
            for layer, grid in layers.items():
                difference = grid[:, :, 0] - grid[:, :, 1]
                summaries[layer] = {name: _describe(v, draws)
                                    for name, v in _groups(difference).items()}
                for i, seed in enumerate(SEEDS):
                    for j, (wall, side) in enumerate(CELLS):
                        first = wall.lower() == side[0]
                        rows.append(dict(seed=seed, scope=scope, metric=metric, layer=layer,
                                         wall=wall, side=side, toward='first' if first else 'second',
                                         long_first_cm=62 if first else 18,
                                         short_first_cm=18 if first else 62,
                                         long=float(grid[i, j, 0]), short=float(grid[i, j, 1]),
                                         contrast=float(difference[i, j])))

    primary = effects['final']['delta']['primary']
    passed = primary['both']['ci95'][0] > 0 and all(primary[k]['mean'] > 0 for k in NAMES)
    interaction = {}
    for layer in TARGETS:
        values = np.array([queries[seed, wall, side, 18]['interaction'][layer]
                           for seed, wall, side in product(SEEDS, WALLS, SIDES)])
        check(np.isfinite(values).all() and (values >= 0).all(), 'invalid interaction norm')
        interaction[layer] = dict(min=float(values.min()), max=float(values.max()),
                                  mean=float(values.mean()), zero=int((values == 0).sum()))
    report = dict(effects=effects, passed=passed, layouts=len(SEEDS), interaction=interaction,
                  bootstrap=dict(draws=10000, seed=411, unit='layout'),
                  primary='Final time slice, symmetric distance, equal weights for 27/33 and four cells',
                  contrast='Long minus short excursion toward the wall, matched O at each action',
                  scope=dict(delta='all four proposal positions', final='last proposal position'),
                  metric=dict(delta='symmetric relative distance', diff='raw difference norm'))
    return report, rows
