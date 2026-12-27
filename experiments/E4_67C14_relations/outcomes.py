"""C14-D. Evaluate sealed forecasts. All labels and witness masks stay here."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C13_applicability import scoring as s
from experiments.E4_67C13_applicability.history_score import metrics
from experiments.E4_67C13_applicability.interleave import compare
from . import targets, transport
from .contribution import B2, CELLS

G1 = '9032aa87234ac861442dc2989d4a238bd343146af70dd42f2fbefde95a4a4b72'
LIMITS = (1, 4, 12, 144)
RANK_REF = ('depth', 'geo', 'H')
ARCHIVED = ('G', 'dual_H_1051', 'dual_H_2027')


def align(x, plans, roster):
    ids = x['ids']
    require(ids.dtype.kind in 'iu' and ids.shape == (90, 144)
            and np.array_equal(ids, plans['near_reveal'])
            and (ids.reshape(90, 12, 12)//CELLS == np.arange(12)[:, None]).all()
            and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), 'C13-G1 anchor alignment')
    require(x['actions'].shape == (90, 34, 3)
            and np.array_equal(x['actions'], roster['actions']), 'D3 action alignment')


def read_forecast(forecast, pin, old, bridge, fit):
    meta = check(forecast, pin)
    x = _npz(forecast/'scores.npz', meta['data'], ('ids', 'actions', 'rank', 'risk'))
    g = check(old, G1)
    plans = _npz(old/'selected.npz', g['selected'], g['methods'])
    roster = _npz(bridge/'roster.npz', check(bridge, s.D3)['roster'],
                  ('groups', 'scenes', 'donors', 'actions'))
    align(x, plans, roster)
    for key, mandatory, shape in [('rank', RANK_REF, (90, 34, 144)),
                                  ('risk', ('base', 'geo', 'H'), (90, 34))]:
        names, values = meta[key+'_names'], x[key]
        require(len(names) == len(set(names)) and set(mandatory) <= set(names)
                and values.shape == (len(names), *shape) and values.dtype == np.float64
                and np.isfinite(values).all(), 'forecast schema '+key)
    rank = dict(zip(meta['rank_names'], x['rank']))
    risk = dict(zip(meta['risk_names'], x['risk']))
    sealed, _ = s.sealed(fit, B2)
    err = float(np.max(abs(risk['base']-sealed['across_motion'])))
    require(err <= 1.e-10 and not set(ARCHIVED).intersection(risk), 'C13-B2 baseline replay')
    risk.update({k: sealed[k] for k in ARCHIVED})
    return x['ids'], rank, risk, err


def proof_masks(packed, role, ids):
    """Roles follow the unique nearby rigid proxy in A, shared across actions."""
    require(packed.dtype == np.uint8 and packed.shape[0] == len(ids)
            and role.shape == (len(ids), packed.shape[-1]*8), 'A packed shape')
    proof = np.unpackbits(packed, axis=-1).astype(bool)
    require(not (proof & (role[:, None] < 0)).any(), 'proof without proxy')
    groups = np.stack([(proof & (role[:, None] == j)).any(-1) for j in (0, 1)])
    require(np.array_equal(proof.any(-1), groups.any(0)) and not groups.all(0).any(),
            'C13-G2 disjoint certificate roles')
    proposed = np.take_along_axis(proof, ids[:, None], axis=2)
    return groups, proposed


def scopes(clock, data, masks, across, roles, proposed):
    """Operate in canonical C9 coordinates, mapping C13 grouped rows back once."""
    block = np.empty((90, 34), bool)
    block.ravel()[data['ix']] = masks['dynamic']
    history = np.empty(90, int)
    history[data['ix'][:, :, 0]//34] = np.arange(90).reshape(30, 3)
    unit = np.broadcast_to(history[:, None], block.shape)
    edges = _npz(clock/'intervals.npz', check(clock, s.CLOCK)['edges'],
                 ('edges', 'contacts'))['edges']
    has = np.zeros_like(block)
    has[edges[:, 0].astype(int), edges[:, 1].astype(int)] = True
    matched = np.zeros_like(block)
    matched.flat[across[:, 0]] = True
    use = dict(BLOCK=block, available=block & roles.any(0), proposed=block & proposed.any(-1),
               absent=block & ~has, matched=matched, matched_missing=matched & ~has)
    require(not (matched & ~block).any() and not (matched & roles[1]).any()
            and [use[k].sum() for k in ('BLOCK', 'available', 'absent', 'matched', 'matched_missing')]
            == [228, 130, 86, 111, 50], 'C13 and C14-A denominators')
    return unit, use


def first_hit(score, proof):
    """Return 1-based rank in the candidate's slate, or zero if there is no hit."""
    require(score.shape == proof.shape and proof.dtype == bool and np.isfinite(score).all(),
            'rank inputs')
    order = np.argsort(-score, axis=-1, kind='stable')
    y = np.take_along_axis(proof, order, axis=-1)
    return np.where(y.any(-1), y.argmax(-1)+1, 0)


def capture(rank, proof, roles, use, unit, scene):
    first = {k: first_hit(v, proof) for k, v in rank.items()}
    require(all(np.array_equal(x > 0, proof.any(-1)) for x in first.values()), 'slate ceiling')
    report = {k: {} for k in rank}
    for budget in LIMITS:
        hits = {k: (x > 0) & (x <= budget) for k, x in first.items()}
        for k, y in hits.items():
            item = {}
            for name, mask in use.items():
                stats = metrics(y, mask, unit, scene)
                stats['hits'] = int(stats['hits'])
                stats['roles'] = [int((mask & y & r).sum()) for r in roles]
                require(sum(stats['roles']) == stats['hits'], 'role accounting')
                item[name] = stats
            item['vs'] = {ref: compare(y, hits[ref], use['BLOCK'], unit, scene)
                          for ref in RANK_REF if ref != k}
            report[k][str(budget)] = item
    return report, {'first__'+k: v for k, v in first.items()}


def risk_table(risk, data, masks, rows, rect):
    units = s.levels(data['ix'], data['scene'], rows)
    report, raw, refs = {}, {}, {}
    for name, z in risk.items():
        result, rates, flags, details, _ = s.evaluate(z, data, masks, rows, rect, units)
        result.update(s.statistics(rates)[0])
        report[name] = result
        refs[name] = rates, flags
        raw['logit__'+name] = z
        for label, values in [('outcome', details), ('rate', rates)]:
            raw.update({f'{label}__{name}__{key}': v for key, v in values.items()})
    for name, (rates, flags) in refs.items():
        for ref in ('base', 'geo', 'G'):
            if name != ref:
                report[name]['vs_'+ref] = s.paired(rates, flags, refs[ref])
    return report, raw


def main(out, forecast, pin, target, clock, table, fit, old, bridge):
    ids, rank, risk, err = read_forecast(forecast, pin, old, bridge, fit)
    data, masks, rows, rect = s.cohort(table, clock)
    dev = _npz(target/'dev.npz', check(target, transport.A)['dev']['data'], targets.FIELDS)
    require(dev['proof'].shape == (90, 34, 2340), 'A grid')
    roles, proof = proof_masks(dev['proof'], dev['role'], ids)
    unit, use = scopes(clock, data, masks, rows['across'], roles, proof)
    location, first = capture(rank, proof, roles, use, unit, data['scene'])
    results, raw = risk_table(risk, data, masks, rows, rect)
    s.verify_g(results['G'])
    population = dict(**s.SIZES, brier_n=2947, pairs={k: len(v) for k, v in rows.items()},
                      capture={k: int(v.sum()) for k, v in use.items()},
                      roles=[int((r & use['BLOCK']).sum()) for r in roles])
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, ids=ids, proof=proof, roles=roles, unit=unit,
                            **{'mask__'+k: v for k, v in use.items()}, **data, **rows, **first, **raw)
    summary = dict(population=population, capture=location, risk=results, max_base_error=err)
    dump(out/'done.json', dict(forecast=pin, target=transport.A, clock=s.CLOCK, table=s.EVAL,
                               fit=B2, old=G1, bridge=s.D3, private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*(v if i == 2 else Path(v) for i, v in enumerate(sys.argv[1:])))
