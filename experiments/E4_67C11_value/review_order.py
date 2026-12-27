"""C11-E1. Check priorities separately from all terminal depth outcomes."""
from math import fsum

import numpy as np
from scipy.special import expit

from wms.safemove import require


def priorities(tick, pixel, hit, inside, move, scores):
    """Choose at most one old source. Stop proposals never influence ordering."""
    require(hit.shape == (len(move), len(tick)) and len(tick) == len(pixel) == len(inside)
            and len(set(zip(tick, pixel))) == len(tick) and min(move.shape) > 0, 'witness panel')
    rows = hit[move]
    counts = rows.sum(0)
    pool = np.flatnonzero(inside & (counts > 0))
    def choose(priority, primary=None):
        if not len(pool):
            return -1
        order = [pixel[pool], tick[pool], -priority[pool]]
        if primary is not None:
            order.append(-primary[pool])
        return int(pool[np.lexsort(order)[0]])
    result = dict(share=choose(counts), age=choose(-tick))
    for key, logit in scores.items():
        require(logit.shape == move.shape and np.isfinite(logit).all(), 'score')
        value = expit(-logit[move])
        priority = np.asarray([fsum(value[col]) for col in rows.T])
        result[key] = choose(priority)
        result['tie_'+key] = choose(priority, counts)
    return result


def impacts(hit, top, current, selected):
    """Columns are distinct source IDs. Abstain only if all stored supports fail."""
    require(top.shape == hit.shape and not (top & ~hit).any() and current.shape == (len(hit),)
            and selected.shape == (hit.shape[1],), 'source sets')
    any_conflict = hit[:, selected].any(1)
    top_conflict = top[:, selected].any(1)
    all_conflict = any_conflict & ~current & ~hit[:, ~selected].any(1)
    require(not (all_conflict & ~top_conflict).any(), 'withdrawal without top conflict')
    return np.stack([any_conflict, top_conflict, all_conflict], axis=1)


def replay(v, scores):
    hit, move = v['hit'], v['actions'].any(1)
    args = (v['tick'], v['pixel'], hit, v['inside'], move)
    order = priorities(*args, scores)
    permuted = priorities(v['tick'], v['pixel'], hit[::-1], v['inside'], move[::-1],
                          {k: x[::-1] for k, x in scores.items()})
    require(order == permuted, 'unsealed tie break')
    def impact(mask):
        return impacts(hit, v['top'], v['current'], mask)
    n = len(v['pixel'])
    selected = {k: np.arange(n) == j for k, j in order.items()}
    selected['all'] = v['inside']
    effects = {k: impact(m & v['deeper']) for k, m in selected.items()}
    effects['centre'] = impact(v['centre'])
    eligible = v['inside'] & hit[move].any(0)
    z = dict(eligible=int(eligible.sum()), old=n, affected=int(hit.any(1).sum()),
             multi=int((hit.sum(1) > 1).sum()), in_bounds=int(v['inside'].sum()),
             complete=int(v['valid'].sum()), deeper=int(v['deeper'].sum()),
             centre=int(v['centre'].sum()), coarse=np.bincount(v['coarse'], minlength=4).tolist(),
             coarse_deeper=np.bincount(v['coarse'][v['deeper']], minlength=4).tolist())
    return order, effects, z
