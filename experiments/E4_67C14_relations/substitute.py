"""C14-F. Score sealed, fixed-H substitutions on the development panel only."""
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.umask(0o077)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C13_applicability import scoring as s
from . import outcomes, replay, targets, transport
from .intervene import margin

ARMS = ('target', 'range', 'score')


def match(ids, valid, proof, distance, score):
    """Return slate positions. Range matching fixes the common set of targets."""
    require(valid.dtype == proof.dtype == bool and not (proof & ~valid).any(),
            'unmeasured proof')
    slot = ids // outcomes.CELLS
    other = np.flatnonzero(valid & ~proof)

    def greedy(left, value):
        i, j = np.nonzero(slot[left, None] == slot[other])
        a, b = left[i], other[j]
        gap = abs(value[a]-value[b])
        used = np.zeros(len(ids), bool)
        selected = {}
        for k in np.lexsort((ids[b], ids[a], gap)):
            if not (used[a[k]] or used[b[k]]):
                selected[a[k]] = b[k]
                used[a[k]] = used[b[k]] = True
        return selected

    near = greedy(np.flatnonzero(proof), distance)
    fixed = np.array(list(near), dtype=int)
    similar = greedy(fixed, score)
    require(near.keys() == similar.keys(), 'target mismatch')
    return np.array([(i, near[i], similar[i]) for i in fixed], int).reshape(-1, 3)


def select(x, proof, block):
    """One matching per distinct dangerous candidate, shared by all contrasts."""
    distance = np.linalg.norm(x['xyz'], axis=-1)
    chosen = np.zeros((len(block), len(ARMS), x['ids'].shape[1]), bool)
    pairs = []
    for i, candidate in enumerate(block):
        h, a = divmod(candidate, 34)
        p = match(x['ids'][h], x['valid'][h], proof[h, a], distance[h], x['ranks']['H'][h, a])
        for arm, positions in enumerate(p.T):
            chosen[i, arm, positions] = True
        pairs.append(np.column_stack((np.full(len(p), i, int), p)))
    require((chosen.sum(2) == chosen[:, :1].sum(2)).all(), 'control multiplicity')
    return chosen, np.concatenate(pairs)


def layout(block, matched, rows):
    """Index one computation per (dangerous candidate, evaluated action)."""
    within = rows['within']
    across = rows['across']
    main = rows['main']
    require(np.array_equal(np.unique(across[:, 0]), matched)
            and (within[:, 0]//34 == within[:, 1]//34).all()
            and (across[:, 0] % 34 == across[:, 1] % 34).all()
            and (main[:, :2]//34 == main[:, 2:]//34).all()
            and (main[:, 2] % 34 == main[:, 3] % 34).all(), 'contrast alignment')
    cases = np.vstack([np.column_stack([block, block]), within])
    index = {tuple(row): i for i, row in enumerate(cases)}
    parents = set(map(tuple, across))
    require(len(index) == len(cases) and all(tuple(r) in parents for r in main[:, :2]),
            'contrast membership')
    owner = np.array([index[c, c] for c in cases[:, 0]])
    panels = dict(BLOCK=block[:, None], matched=matched[:, None],
                  **{name: rows[name] for name in ('within', 'across', 'main')})
    links = {}
    for name, row in panels.items():
        # Each row's receiver is column 0, plus 1 within history or 2 in a rectangle.
        columns = {'within': [0, 1], 'main': [0, 2]}.get(name, [0])
        refs = np.array([[index[r[0], r[k]] for k in columns] for r in row], int)
        links[name] = (columns, refs)
    return cases, owner, panels, links


def substitute(x, cases, owner, chosen, name):
    """Re-pool the evaluated action's own logits after simultaneous replacement."""
    idx = cases[:, 1]
    require((cases[:, 0]//34 == idx//34).all(), 'history mixing')
    orig, alt = [x['ranks'][key].reshape(-1, chosen.shape[-1])[idx] for key in ('H', name)]
    z = np.column_stack([x['subset'](np.where(mask, alt, orig), idx)
                         for mask in chosen[owner].transpose(1, 0, 2)])
    empty = ~chosen[owner, 0].any(1)
    require(z.shape == (len(cases), len(ARMS)) and np.isfinite(z).all()
            and (z[empty] == x['original'].ravel()[idx[empty], None]).all(),
            'empty or nonfinite intervention')
    return z


def exposure(score, valid, selected):
    """Stable global ranking before intervention. Count touched cells and actions."""
    order = np.argsort(-np.where(valid, score, -np.inf), axis=1, kind='stable')
    hits = np.take_along_axis(selected, order[:, None], axis=2)
    report = {}
    for i, name in enumerate(('proof', *ARMS)):
        report[name] = {str(k): dict(cells=int(hits[:, i, :k].sum()),
                                     actions=int(hits[:, i, :k].any(1).sum()))
                        for k in (1, 4, 12)}
    return report


def balance(x, proof, block, chosen, pairs, keep):
    """Cell-weighted descriptive diagnostics, before the intervention."""
    h, a = np.divmod(block, 34)
    score = x['ranks']['H'][h, a]
    distance = np.linalg.norm(x['xyz'][h], axis=-1)
    use = np.concatenate([proof[h, a, None], chosen], axis=1)
    count = use[keep].sum(-1)
    report = dict(proposed=int(count[:, 0].sum()), paired=int(count[:, 1].sum()),
                  unmatched=int((count[:, 0]-count[:, 1]).sum()),
                  exposure=exposure(score[keep], x['valid'][h[keep]], use[keep]))
    i, target, near, similar = pairs[keep[pairs[:, 0]]].T
    report['source_drop'] = {}
    for key in replay.NAMES[1:]:
        delta = score-x['ranks'][key][h, a]
        arm_drops = {}
        for arm, index in zip(ARMS, (target, near, similar)):
            d = delta[i, index]
            arm_drops[arm] = (dict(mean=float(d.mean()), mean_abs=float(abs(d).mean()))
                              if len(d) else None)
        report['source_drop'][key] = arm_drops
    for name, ctrl in [('range', near), ('score', similar)]:
        report[name] = {}
        for metric, v in [('range_m', distance), ('H_logit', score)]:
            d = v[i, target]-v[i, ctrl]
            report[name][metric] = dict(mean=float(d.mean()), mae=float(abs(d).mean()),
                                        maximum=float(abs(d).max())) if len(d) else None
    return report


def effects(original, altered, free):
    """Use recomputed logits directly, including at the zero alarm boundary."""
    def gap(z):
        return z[:, 0] if z.shape[1] == 1 else margin(z)

    def correct(z):
        return (z[:, 0] >= 0) & (z[:, 1:] < 0).all(1)

    initial = gap(original)
    ordered, good = initial > s.TOL, correct(original)
    values = dict(alarm=original[:, 0] >= 0)
    if original.shape[1] > 1:
        values.update(ordered=ordered, correct=good)
    for name, z in zip(ARMS, altered):
        after = gap(z)
        values[name+'_drop'] = initial-after
        alarm = z[:, 0] >= 0
        values[name+'_off'] = values['alarm'] & ~alarm
        values[name+'_on'] = ~values['alarm'] & alarm
        if original.shape[1] > 1:
            ok = correct(z)
            values[name+'_order_gain'] = ~ordered & (after > s.TOL)
            values[name+'_order_loss'] = ordered & (after <= s.TOL)
            values[name+'_gain'] = ~good & ok
            values[name+'_loss'] = good & ~ok
            values[name+'_risk_drop'] = original[:, 0]-z[:, 0]
        if free is not None:
            left, right = original[:, free], z[:, free]
            values[name+'_free_drop'] = left-right
            values[name+'_free_abs'] = abs(left-right)
            values[name+'_free_off'] = (left >= 0) & (right < 0)
            values[name+'_free_on'] = (left < 0) & (right >= 0)
    for name in ARMS[1:]:
        values['vs_'+name] = values['target_drop']-values[name+'_drop']
    return values


def stats(values, units, scene, support):
    """No imputation for a missing matched subset or a single supported scene."""
    if not support.any():
        return dict(n=0)
    v = {k: col[support] for k, col in values.items()}
    ids, by_scene = s.by_scene(list(v.values()), units[support], scene)
    out = dict(n=int(support.sum()), scenes=len(ids),
               counts={k: int(z.sum()) for k, z in v.items() if z.dtype == bool},
               mean={k: float(z.mean()) for k, z in v.items() if z.dtype != bool},
               macro={k: float(m.mean()) for k, m in zip(v, by_scene.T) if v[k].dtype != bool},
               signs={}, scene_excess={}, leave={})
    for k in ('target_drop', 'range_drop', 'score_drop', 'vs_range', 'vs_score'):
        z = v[k]
        out['signs'][k] = dict(plus=int((z > s.TOL).sum()), minus=int((z < -s.TOL).sum()),
                               tie=int((abs(z) <= s.TOL).sum()))
        m = by_scene[:, list(v).index(k)]
        if k.startswith('vs_'):
            out['scene_excess'][k] = dict(zip(map(str, ids), m.tolist()))
        if len(m) > 1:
            leave = s.leave(m)
            out['leave'][k] = [float(leave.min()), float(leave.max())]
    return out


def contrast(original, local, row, links):
    columns, refs = links
    z = original.ravel()[row]
    changed = np.repeat(z[None], len(ARMS), axis=0)
    for col, ref in zip(columns, refs.T):
        changed[:, :, col] = local[ref].T
    return effects(z, changed, columns[1] if len(columns) == 2 else None)


def coverage(row, matched, units, scene, roles, proof):
    source = row[:, 0]
    available = roles.any(0).ravel()[source]
    proposed = proof.any(2).ravel()[source]
    result = {}
    for name, use in [('all', np.ones(len(row), bool)), ('available', available),
                      ('proposed', proposed), ('supported', matched)]:
        u = units[use]
        result[name] = dict(n=int(use.sum()), candidates=len(np.unique(source[use])),
                            units=len(np.unique(u)), groups=len(np.unique(u//3)),
                            scenes=len(np.unique(scene[u//3])))
    return result


def evaluate(x, data, masks, rows, rect, roles, proof, unit, use):
    block, matched = [np.flatnonzero(use[k]) for k in ('BLOCK', 'matched')]
    chosen, pairs = select(x, proof, block)
    cases, owner, panels, links = layout(block, matched, rows)
    scene = data['scene']
    units = s.levels(data['ix'], scene, rows)
    units.update(BLOCK=unit.ravel()[block], matched=unit.ravel()[matched])
    supported = chosen[:, 0].any(1)
    population, balance_report, local, full = {}, {}, {}, {}
    private = dict(**data, roles=roles, proof=proof, unit=unit, chosen=chosen, pairs=pairs,
                   cases=cases, owner=owner, **{k: x[k] for k in ('ids', 'valid', 'xyz', 'actions')},
                   **{'mask__'+k: v for k, v in use.items()})
    for name, row in panels.items():
        keep = supported[links[name][1][:, 0]]
        population[name] = coverage(row, keep, units[name], scene, roles, proof)
        private[name] = row
        private['unit__'+name] = units[name]
        private['refs__'+name] = links[name][1]
        if name in ('BLOCK', 'matched'):
            balance_report[name] = balance(x, proof, block, chosen, pairs,
                                           use[name].ravel()[block])
    for name in replay.NAMES:
        raw = x['ranks'][name]
        z = x['risk'](raw)
        require(z.shape == x['original'].shape and np.isfinite(z).all()
                and np.array_equal(x['subset'](raw.reshape(-1, 144)[cases[:, 1]], cases[:, 1]),
                                   z.ravel()[cases[:, 1]]), 'action replay '+name)
        private['all__'+name] = z
        result, rates, flags, _, _ = s.evaluate(z, data, masks, rows, rect, units)
        result.update(s.statistics(rates)[0])
        full[name] = result
        if name == 'H':
            require(np.array_equal(z, x['original']), 'baseline')
            reference = rates, flags
            continue
        result['vs_H'] = s.paired(rates, flags, reference)
        replaced = substitute(x, cases, owner, chosen, name)
        private['local__'+name] = replaced
        local[name] = {}
        for panel, row in panels.items():
            values = contrast(x['original'], replaced, row, links[panel])
            keep = supported[links[panel][1][:, 0]]
            local[name][panel] = dict(all=stats(values, units[panel], scene, np.ones(len(row), bool)),
                                      supported=stats(values, units[panel], scene, keep))
    return dict(population=population, balance=balance_report, local=local, all_cells=full), private


def main(out, archive, pin, target, clock, table):
    x = replay.read(archive, pin)
    data, masks, rows, rect = s.cohort(table, clock)
    dev = _npz(target/'dev.npz', check(target, transport.A)['dev']['data'], targets.FIELDS)
    ids = x['ids']
    require(dev['proof'].shape == (90, 34, 2340) and ids.shape == (90, 144)
            and ids.dtype.kind in 'iu' and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
            and (ids//outcomes.CELLS == np.repeat(np.arange(12), 12)).all()
            and np.array_equal(x['valid'], np.take_along_axis(dev['valid'], ids, 1))
            and x['xyz'].shape == (90, 144, 3) and np.isfinite(x['xyz']).all()
            and x['original'].shape == (90, 34) and tuple(x['ranks']) == replay.NAMES
            and all(a.shape == (90, 34, 144) and np.isfinite(a).all()
                    for a in x['ranks'].values()), 'C14-A/F alignment')
    roles, proof = outcomes.proof_masks(dev['proof'], dev['role'], ids)
    require(not (proof & ~x['valid'][:, None]).any()
            and not roles.any(0).ravel()[data['ix'][masks['free']]].any(), 'A proof conflict')
    unit, use = outcomes.scopes(clock, data, masks, rows['across'], roles, proof)
    summary, private = evaluate(x, data, masks, rows, rect, roles, proof, unit, use)
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **private)
    dump(out/'done.json', dict(replay=pin, target=transport.A, clock=s.CLOCK, table=s.EVAL,
                               arms=ARMS, alternatives=replay.NAMES[1:],
                               private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*(v if i == 2 else Path(v) for i, v in enumerate(sys.argv[1:])))
