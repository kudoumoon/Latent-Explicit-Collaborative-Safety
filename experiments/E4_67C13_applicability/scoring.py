"""C13-B3. Evaluate every sealed B2 logit on the C12 panels, without fitting."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import expit

from wms.safemove import require
from experiments.E4_67C9_motion.metrics import LENGTH, TOL, _reduce, _scores
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check, VALUE
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C11_value.screen import shifted
from experiments.E4_67C12_diagnosis.contrast import panels, EVAL, D3, transition
from experiments.E4_67C12_diagnosis.exchange import history_ids
from .likelihood import MODES, variants, MARGIN, D0, D2, BLOCKS

CLOCK = 'a2eb4a7575a3cb5806f241ca431ef87b267d5dd73c03d08070acaeee1e67d4be'
SIZES = dict(dynamic=228, free=2719, contact=11, navigation=12, stop=90)


def sealed(fit, pin):
    meta = check(fit, pin)
    require((meta['margin'], meta['rays'], meta['model'], meta['roster']) == (MARGIN, D0, D2, D3)
            and digest(fit/'fits.json') == meta['audit']
            and digest(fit/'weights.npz') == meta['weights'], 'B2 provenance')
    inputs = {f'{m}_{k}': cols for m in MODES for k, cols in variants()}
    audit = json.loads((fit/'fits.json').read_bytes())['stats']
    require({k: v['inputs'] for k, v in audit.items()} == inputs, 'B2 designs')
    swaps = [f'{m}_{k}' for m in MODES for k, cols in variants()
             if k == 'motion' or k == cols[-1]]
    clocks = [k+'_time' for k in swaps if BLOCKS.get(inputs[k][-1]) == 576]
    names = ['G', *inputs, *(f'{k}_donor{j}' for k in swaps for j in (1, 2))]
    scores = _npz(fit/'logits.npz', meta['logits'], names)
    parts = _npz(fit/'components.npz', meta['components'], swaps+clocks)
    require(all(x.shape == ((90, 34, 2, 2) if k in clocks else (90, 34))
                and x.dtype == np.float64 and np.isfinite(x).all()
                for block in (scores, parts) for k, x in block.items()), 'B2 scores')
    for k in clocks:
        require(np.allclose(parts[k].sum((2, 3)), parts[k[:-5]], atol=1e-10, rtol=0), k)
    return scores, {k: parts[k] for k in swaps}


def verify_exchange(scores, parts, arms):
    # C11 registration appends arms in increasing blind input order.
    groups = np.sort(arms, axis=1)
    for j in (1, 2):
        donor = shifted(np.arange(groups.size), groups, j)
        for k, part in parts.items():
            expected = scores[k]-part+part[donor]
            key = f'{k}_donor{j}'
            require(np.allclose(scores[key], expected, atol=1e-10, rtol=0), 'exchange '+key)


def cohort(table, clock):
    info, a = check(table, EVAL), check(clock, CLOCK)
    require(info['source'] == VALUE and a['parents'][-1] == EVAL, 'C11 and C13-A binding')
    data = _npz(table/'evaluation.npz', info['private'], ('ix', 'y', 'gate', 'scene'))
    c = _npz(clock/'pairs.npz', a['pairs'], ('rows', 'common', 'names'))
    ix, y, gate, scene = (data[k] for k in ('ix', 'y', 'gate', 'scene'))
    require(ix.shape == y.shape == gate.shape == (30, 3, 34) and gate.dtype == bool
            and np.array_equal(np.sort(ix.ravel()), np.arange(3060))
            and (ix//34 == ix[:, :, :1]//34).all() and (ix % 34 == ix[:, :1] % 34).all()
            and scene.shape == (30,) and np.array_equal(np.unique(scene), np.arange(22)),
            'C11 action and history permutation')
    move = LENGTH > 0
    masks = dict(dynamic=move & gate & (y == 1), free=move & gate & (y == 0),
                 contact=move & gate & (y == 2), navigation=move & ~gate,
                 stop=np.broadcast_to(~move, y.shape))
    names = c['names'].ravel()[ix]
    for (k, use), label in zip(masks.items(), ('BLOCK', 'FREE', 'CONTACT', 'navigation', 'stop')):
        require(use.sum() == SIZES[k] and np.array_equal(use, names == label), 'stratum '+k)
    rows, rect = panels(ix, y, gate)
    x = c['common']
    require(np.array_equal(rows['across'], c['rows']) and x.shape == (180, 6), 'A order')
    common, neither = x[:, 3] > 0, (x[:, :2] == 0).all(1)
    require((common.sum(), neither.sum()) == (86, 84) and not (common & neither).any(), 'A strata')
    rows.update(common=rows['across'][common], neither=rows['across'][neither])
    return data, masks, rows, rect


def levels(ix, scene, rows):
    """Average within a history for within, within a history pair otherwise."""
    result = {}
    for name, row in rows.items():
        if name == 'within':
            inverse = np.empty(ix.shape[0]*3, int)
            inverse[ix[:, :, 0]//34] = np.arange(inverse.size).reshape(-1, 3)
            unit = inverse[row[:, 0]//34]
            require((row[:, 0]//34 == row[:, 1]//34).all(), 'within history')
        else:
            unit = history_ids(ix, scene, row)[2]
        result[name] = unit
    return result


def by_scene(values, unit, scene):
    u, first, _ = _reduce(unit, np.column_stack(values))
    g, groups, _ = _reduce(u//3, first)
    ids, rates, _ = _reduce(scene[g], groups)
    return ids, rates


def leave(v):
    require(len(v) > 1, 'leave-one requires multiple scenes')
    return (v.sum()-v)/(len(v)-1)


def pair_outcomes(x):
    a, b = x.T
    d = a-b
    return dict(ordered=d > TOL, tie=abs(d) <= TOL, wrong=d < -TOL,
                both_correct=(a >= 0) & (b < 0))


def evaluate(z, data, masks, rows, rect, units):
    ix, y, scene = data['ix'], data['y'], data['scene']
    s = z.ravel()[ix]
    report, rates, flags, raw = {}, {}, {}, {}
    for name, row in rows.items():
        if name == 'main':
            result = _scores(s, rect, False, False)[0]
            selected = {k: result[k] for k in ('primary', 'tie', 'loss', 'four_correct')}
            keys = ('primary', 'four_correct')
        else:
            selected = pair_outcomes(z.ravel()[row])
            keys = ('ordered', 'both_correct')
        report[name] = {k: int(v.sum()) for k, v in selected.items()}
        require(sum(list(report[name].values())[:3]) == len(row), 'order partition')
        _, group_rates = by_scene([selected[k] for k in keys], units[name], scene)
        for k, v in zip(keys, group_rates.T):
            label = k if name == 'main' else name if k == 'ordered' else name+'_both'
            rates[label], flags[label] = v, selected[k]
        raw[name] = np.column_stack(list(selected.values()))

    valid = masks['dynamic'] | masks['free']
    error = (expit(s[valid])-y[valid])**2
    cell_scene = np.broadcast_to(scene[:, None, None], y.shape)
    rates['brier'] = _reduce(cell_scene[valid], error[:, None])[1].ravel()
    alarm = s >= 0
    counts = {k: int(alarm[m].sum()) for k, m in masks.items()}
    for k in ('dynamic', 'free'):
        mask = masks[k]
        rates[k+'_alarm'] = _reduce(cell_scene[mask], alarm[mask, None])[1].ravel()
    scene_alarms = {k: np.bincount(cell_scene[m & alarm], minlength=len(rates['brier'])).tolist()
                    for k, m in masks.items()}
    flags.update(dynamic=alarm[masks['dynamic']], free=~alarm[masks['free']])
    report['absolute'] = dict(alarms=counts, brier=float(error.mean()))
    raw.update(brier=error, alarm=alarm)
    return report, rates, flags, raw, scene_alarms


def statistics(rates):
    return (dict(macro={k: float(v.mean()) for k, v in rates.items()},
                 leave={k: [float(leave(v).min()), float(leave(v).max())] for k, v in rates.items()}),
            {k: dict(rate=v.tolist(), leave=leave(v).tolist()) for k, v in rates.items()})


def paired(rates, flags, reference):
    other, old = reference
    report = {k: {t: n for t, n in transition(old[k], x).items() if t in ('gain', 'loss')}
              for k, x in flags.items()}
    delta = {k: r-other[k] for k, r in rates.items()}
    report.update(statistics(delta)[0])
    return report


def verify_g(g):
    require((g['within']['ordered'], g['across']['ordered'], g['main']['primary'],
             g['main']['four_correct']) == (668, 128, 180, 12)
            and abs(g['macro']['primary']-.408429039642275) < 1e-13
            and abs(g['macro']['four_correct']-.0875) < 1e-13
            and abs(g['absolute']['brier']-.04929836331152469) < 1e-13
            and all(g['absolute']['alarms'][k] == n for k, n in
                    dict(dynamic=57, free=23, contact=0, navigation=0).items()), 'C12 G replay')


def main(out, fit, pin, table, clock):
    scores, pieces = sealed(fit, pin)
    data, masks, rows, rect = cohort(table, clock)
    verify_exchange(scores, pieces, data['ix'][:, :, 0]//34)
    scene = data['scene']
    units = levels(data['ix'], scene, rows)
    require(np.array_equal(units['main'], 3*rect[0]+rect[1]), 'C9 pair grouping')
    population = {}
    for k, u in units.items():
        population[k] = dict(n=len(u), units=len(np.unique(u)), groups=len(np.unique(u//3)),
                             scenes=np.unique(scene[u//3]).tolist())
    cells = np.broadcast_to(scene[:, None, None], data['y'].shape)
    population['absolute'] = dict(n=SIZES, brier_n=2947, scenes=np.unique(scene).tolist(),
                                  alarm_scenes={k: np.unique(cells[masks[k]]).tolist()
                                                for k in ('dynamic', 'free')},
                                  by_scene={k: np.bincount(cells[m], minlength=22).tolist()
                                            for k, m in masks.items()})
    models, detail, references = {}, {}, {}
    raw = dict(**rows, **data)
    first = ['G', *(m+'_motion' for m in MODES)]
    for key in [*first, *(k for k in scores if k not in first)]:
        report, rates, flags, saved, alarms = evaluate(scores[key], data, masks, rows, rect, units)
        stats, full = statistics(rates)
        report.update(stats)
        detail[key] = dict(metrics=full, alarms=alarms)
        if key in first:
            references[key] = rates, flags
        if key == 'G':
            verify_g(report)
        else:
            report['vs_G'] = paired(rates, flags, references['G'])
            motion = key.split('_')[0]+'_motion'
            if key != motion:
                report['vs_motion'] = paired(rates, flags, references[motion])
        models[key] = report
        raw.update({key+'__'+k: v for k, v in saved.items()})
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **raw)
    dump(out/'done.json', dict(fit=pin, table=EVAL, clock=CLOCK, private=digest(out/'private.npz'),
                               scenes=dump(out/'scenes.json', detail),
                               summary=dump(out/'summary.json', dict(population=population,
                                                                     models=models))))


if __name__ == '__main__':
    out, fit, pin, table, clock = sys.argv[1:]
    main(Path(out), Path(fit), pin, Path(table), Path(clock))
