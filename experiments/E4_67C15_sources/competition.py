"""C15-H. Separate competing addresses from changes in pooling."""
from pathlib import Path
import sys
import numpy as np
from wms.safemove import require
from experiments.E4_67C11_value.intake import digest
from experiments.E4_67C11_value.panels import check
from . import role_score as d, memory

PANELS = ('partial', 'isolated', 'full_grid_missing', 'direct', 'primary', 'secondary')
CELLS = ('restricted_mean', 'restricted_max', 'all_mean', 'all_max')
TRANSITIONS = ((0, 1), (1, 3), (0, 2), (2, 3), (0, 3))


def compute(scores, rows, role):
    h, target, a, b = rows.T
    same = role[h] == target[:, None]
    require(same.any(1).all(), 'proxy missing')
    left, right = scores[h, a], scores[h, b]
    diff = left-right
    restricted = [np.where(same, x, -np.inf).max(-1) for x in (left, right)]
    delta = np.column_stack(((diff*same).sum(1)/same.sum(1),
                             restricted[0]-restricted[1], diff.mean(-1),
                             left.max(-1)-right.max(-1)))
    owner = np.column_stack([role[h, x.argmax(1)] for x in (left, right)])
    return delta, np.where(owner == target[:, None], 0, np.where(owner < 0, 1, 2))


def summarize(delta, owner, h, unit, scene):
    res = {}
    wins = (delta > d.TOL).astype(float)
    for i, name in enumerate(CELLS):
        res[name] = dict(**d.hierarchy(wins[:, i], h, unit, scene),
                         wins=int(wins[:, i].sum()), ties=int((abs(delta[:, i]) <= d.TOL).sum()))
    for i, j in TRANSITIONS:
        diff = wins[:, j]-wins[:, i]
        item = d.hierarchy(diff, h, unit, scene)
        item.update(gain=int((diff > 0).sum()), loss=int((diff < 0).sum()))
        if (i, j) == (1, 3):
            for flag, side in ((-1, 'loss'), (1, 'gain')):
                v = owner[diff == flag]
                item[side+'_owners'] = np.bincount(3*v[:, 0]+v[:, 1],
                                                   minlength=9).reshape(3, 3).tolist()
        res[CELLS[i]+'_to_'+CELLS[j]] = item
    contrast = wins @ [1., -1., -1., 1.]
    res['interaction'] = dict(**d.hierarchy(contrast, h, unit, scene), net=int(contrast.sum()))
    return res


def main(out, fit, pin, scored, score_pin, old, bridge):
    ids, scores, _ = d.read(fit, pin, old, bridge)
    meta = check(scored, score_pin)
    path = scored/'private.npz'
    require(meta['fit'] == pin and digest(path) == meta['private'], 'D2')
    summary, raw = {}, {}
    with np.load(path, allow_pickle=False) as x:
        require(np.array_equal(ids, x['ids']), 'D2 addresses')
        idx = x['oracle_mean_index']
        rows, role, unit, scene = x['rows'][idx], x['role'], x['unit'], x['scene']
        select = {k: x['pair__'+k][idx] for k in PANELS}
        select['strict_missing'] = select['isolated'] & select['full_grid_missing']
        raw.update(rows=rows, unit=unit, scene=scene, **select)
        for name, z in scores.items():
            diff, owner = compute(z, rows, role)
            require(np.array_equal(diff[:, 0], x['oracle_mean__'+name])
                    and np.array_equal(diff[:, 3], x['all_max__'+name][idx]), 'D2 replay')
            summary[name] = {k: summarize(diff[m], owner[m], rows[m, 0], unit, scene)
                             for k, m in select.items()}
            raw['diff__'+name] = diff
            raw['owner__'+name] = owner
    memory.save(out, dict(competition_script=digest(__file__), fit=pin, scored=score_pin),
                summary, raw)


if __name__ == '__main__':
    main(*(x if i in (2, 4) else Path(x) for i, x in enumerate(sys.argv[1:])))
