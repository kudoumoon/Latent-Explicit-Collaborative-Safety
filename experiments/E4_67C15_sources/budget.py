"""C15-G. Independent physical queries under a fixed, per-action budget."""
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C14_relations import outcomes as d
from . import readout, role_score, memory

K = 4


def order(x):
    require(np.isfinite(x).all(), 'invalid score')
    return np.argsort(-x, axis=-1, kind='stable')[..., :K]


def alternate(a, b):
    """P, second, P, second. Skip an already chosen address within each turn."""
    target = np.empty_like(a)
    for j, source in enumerate((a, b, a, b)):
        fresh = ~(target[..., None, :j] == source[..., None]).any(-1)
        require(fresh.any(-1).all(), 'exhausted')
        target[..., j] = np.take_along_axis(source, fresh.argmax(-1)[..., None], -1)[..., 0]
    require((np.diff(np.sort(target, axis=-1), axis=-1) > 0).all(), 'duplicate')
    return target


def slates(alignment, scores, trace, previous):
    plans = {k: order(v) for k, v in scores.items()}
    plans.update({'old_'+k: order(previous[k]) for k in ('H', 'geo')})
    plans['near'] = order(alignment['r'].max(-1))
    for name, (_, parts) in trace.items():
        plans['part_'+name] = order(parts)
    for key in ('near', 'role_H', 'role_geo', 'old_geo', 'old_H',
                *('part_'+m for m in trace)):
        plans['add_'+key] = alternate(plans['proof_H'], plans[key])
    plans['dual_geo'] = alternate(plans['proof_geo'], plans['near'])
    return plans


def blind(out, fit, pin, model, trained, old, bridge, archive):
    a, z, trace = readout.predictions(fit, pin)
    ids, scores, roster = role_score.read(model, trained, old, bridge)
    m = check(archive, memory.D1)
    original = _npz(archive/'scores.npz', m['data'], ('ids', 'actions', 'rank', 'risk'))
    require(check(fit, pin)['source'] == check(model, trained)['tokens']
            and np.array_equal(ids, a['ids']) and np.array_equal(ids, original['ids'])
            and np.array_equal(a['actions'], roster['actions'])
            and np.array_equal(a['actions'], original['actions']), 'joint alignment')
    previous = dict(zip(m['rank_names'], original['rank'], strict=True))
    plans = slates(a, scores, trace, previous)
    raw = {k: np.take_along_axis(ids[:, None, :], v, -1) for k, v in plans.items()}
    with (out/'addresses.npz').open('xb') as f:
        np.savez_compressed(f, **raw, ids=ids, alarm=(z['H'] >= 0))
    dump(out/'done.json', dict(script=digest(__file__), fit=pin, model=trained,
                               old=memory.D1, methods=list(plans), k=K,
                               addresses=digest(out/'addresses.npz')))


def counts(hit, alarm, scopes, unit, scene):
    rows = {}
    for name, mask in scopes.items():
        row = d.metrics(hit, mask, unit, scene)
        row.update(lookups=K*row['n'], gated_lookups=K*int((mask & alarm).sum()),
                   gated_hits=int((mask & hit & alarm).sum()),
                   suppressed=int((mask & hit & ~alarm).sum()))
        rows[name] = row
    return rows


def score(out, query, pin, target, original, clock, table):
    meta = check(query, pin)
    require(meta['script'] == digest(__file__) and meta['k'] == K, 'frozen reader')
    plans = _npz(query/'addresses.npz', meta['addresses'], ['ids', 'alarm', *meta['methods']])
    ids, alarm = plans.pop('ids'), plans.pop('alarm')
    data, masks, rows, _ = readout.s.cohort(table, clock)
    old = readout.overlap.private(original, check(original, memory.D2), ['ids', 'proof', 'ix'])
    dev = _npz(target/'dev.npz', check(target, readout.transport.A)['dev']['data'],
               readout.targets.FIELDS)
    roles, proof = d.proof_masks(dev['proof'], dev['role'], ids)
    unit, use = d.scopes(clock, data, masks, rows['across'], roles, proof)
    require(np.array_equal(ids, old['ids']) and np.array_equal(proof, old['proof'])
            and np.array_equal(old['ix'], data['ix']) and use['proposed'].sum() == 91,
            'address or evaluation mismatch')
    use.update(only_grid=use['available'] & ~use['proposed'],
               no_grid=use['BLOCK'] & ~use['available'],
               missed=use['BLOCK'] & ~alarm, warned=use['BLOCK'] & alarm)
    for k in ('free', 'contact', 'navigation', 'stop'):
        m = np.empty_like(alarm)
        m.ravel()[data['ix']] = masks[k]
        use[k] = m
    use['moving'] = ~use.pop('stop')
    full = np.unpackbits(dev['proof'], axis=-1).astype(bool)
    require(use['moving'].sum() == 2970 and not (full.any(-1) &
            (use['free'] | use['contact'])).any(), 'strata')
    rates, hits, raw = {}, {}, {}
    for name, v in plans.items():
        require(v.shape == (90, 34, K) and (np.diff(np.sort(v, axis=-1)) > 0).all()
                and (v[..., None] == ids[:, None, None, :]).any(-1).all(), 'four addresses')
        bit = np.take_along_axis(full, v, axis=2)
        hit = bit.any(2)
        require(not (hit & ~proof.any(-1)).any(), 'upper bound')
        hits[name], raw[name] = hit, bit
        rates[name] = counts(hit, alarm, use, unit, data['scene'])
    contrasts = {}
    for name in ('add_part_H', 'add_role_H'):
        contrasts[name] = {k: {m: d.compare(hits[name], v, use[m], unit, data['scene'])
                               for m in ('BLOCK', 'absent', 'missed')}
                           for k, v in hits.items() if k != name}
    result = dict(results=rates, compare=contrasts, masks={k: int(v.sum()) for k, v in use.items()},
                  slate_missing=int((use['absent'] & use['proposed']).sum()))
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **raw, alarm=alarm, unit=unit, scene=data['scene'])
    dump(out/'done.json', dict(query=pin, script=digest(__file__), target=readout.transport.A,
                               clock=readout.s.CLOCK, table=readout.s.EVAL, old=memory.D2,
                               private=digest(out/'private.npz'), summary=dump(out/'summary.json', result)))


if __name__ == '__main__':
    operation, *args = sys.argv[1:]
    require(operation in ('blind', 'score'), 'operation')
    pins = {2, 4} if operation == 'blind' else {2}
    fn = blind if operation == 'blind' else score
    fn(*(x if i in pins else Path(x) for i, x in enumerate(args)))
