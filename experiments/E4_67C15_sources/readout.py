"""C15-C3. Score archived readouts separately from fitting."""
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from experiments.E4_67C11_value.intake import digest
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C13_applicability import scoring as s
from experiments.E4_67C14_relations import outcomes as d, overlap, transport, targets
from . import binding as b, memory


def motion_layout(r):
    """NPZ flattens a non-contiguous tensor. Restore link.proximity's reduction order."""
    require(r.ndim == 4 and r.dtype == np.float64, 'segment format')
    return r.transpose(0, 2, 3, 1).copy(order='C').transpose(0, 3, 1, 2)


def predictions(fit, pin):
    meta = check(fit, pin)
    require(meta['geometry'] == b.tokens.MOVE and meta['bank'] == b.tokens.FIELD, 'C14 motion')
    alignment = _npz(fit/'alignment.npz', meta['align'], ('ids', 'actions', 'r', 'mu', 'sd'))
    alignment['r'] = motion_layout(alignment['r'])
    z, trace = {}, {}
    for key, v in meta['runs'].items():
        path = fit/(key+'.npz')
        require(digest(path) == v['sha'], 'forecast integrity')
        with np.load(path, allow_pickle=False) as a:
            z.update({k: a[k] for k in v['fields']})
            if key in ('X', *b.VIS):
                q, parts = a['q'], a['parts']
                eq = np.einsum('hait,hit->hai', b.centre(alignment['r']), q)/144
                require(np.array_equal(eq, parts)
                        and np.max(abs(z[key]-z[key+'_cut']-parts.sum(-1))) < 1.e-9, key)
                trace[key] = q, parts
    require(len(z) == 41 and all(u.shape == (90, 34) and np.isfinite(u).all()
                                  for u in z.values()), 'forecasts')
    return alignment, z, trace


def audit(align, z, target, original, clock, table, bridge):
    data, masks, rows, rect = s.cohort(table, clock)
    fields = ['ids', 'proof', 'roles', 'unit', 'first__geo', 'first__H', 'logit__base',
              'logit__G', 'logit__geo', 'logit__H', *data]
    old = overlap.private(original, check(original, memory.D2), fields)
    acts = _npz(bridge/'roster.npz', check(bridge, s.D3)['roster'],
                ('groups', 'scenes', 'donors', 'actions'))['actions']
    require(all(np.array_equal(old[k], v) for k, v in data.items())
            and np.array_equal(old['ids'], align['ids'])
            and np.array_equal(acts, align['actions'])
            and np.max(abs(old['logit__base']-z['base'])) <= 1.e-10, 'replay and alignment')
    dev = _npz(target/'dev.npz', check(target, transport.A)['dev']['data'], targets.FIELDS)
    roles, proof = d.proof_masks(dev['proof'], dev['role'], align['ids'])
    unit, use = d.scopes(clock, data, masks, rows['across'], roles, proof)
    require(np.array_equal(roles, old['roles']) and np.array_equal(proof, old['proof'])
            and np.array_equal(unit, old['unit']) and use['proposed'].sum() == 91, 'claims')
    return data, masks, rows, rect, old, use, dev


def relative(z, data, masks, rows, rect):
    units = s.levels(data['ix'], data['scene'], rows)
    report, paired = {}, {}
    for name, score in z.items():
        result, rates, flags, _, _ = s.evaluate(score, data, masks, rows, rect, units)
        result.update(s.statistics(rates)[0])
        report[name] = result
        paired[name] = rates, flags
    s.verify_g(report['G'])
    for key in ('H', 'X'):
        report[key]['vs'] = {k: s.paired(*paired[key], v)
                             for k, v in paired.items() if k != key}
        roll = np.stack([z[f'{key}_rotate{i}'] for i in range(1, 12)]+[z[key]])
        require(np.max(abs(z[key+'_cut']-roll.mean(0))) < 1.e-9, 'permutation mean')
    return report


def locate(first, use, unit, scene):
    summary = {}
    for budget in (1, 4, 12):
        hits = {k: (v > 0) & (v <= budget) for k, v in first.items()}
        table = {}
        for name, value in hits.items():
            table[name] = {k: d.metrics(value, m, unit, scene) for k, m in use.items()}
            if name in ('H', 'abs_H'):
                table[name]['vs'] = {k: d.compare(value, v, use['BLOCK'], unit, scene)
                                     for k, v in hits.items() if k != name}
        summary[str(budget)] = table
    return summary


def main(out, fit, pin, target, original, clock, table, bridge):
    a, z, trace = predictions(fit, pin)
    data, masks, rows, rect, old, use, _ = audit(a, z, target, original, clock, table, bridge)
    z.update(G=old['logit__G'], old_H=old['logit__H'], old_geo=old['logit__geo'])
    report = relative(z, data, masks, rows, rect)
    first = dict(near=d.first_hit(a['r'].max(-1), old['proof']),
                 old_H=old['first__H'], old_geo=old['first__geo'])
    for name, (_, parts) in trace.items():
        first[name] = d.first_hit(parts, old['proof'])
        first['abs_'+name] = d.first_hit(abs(parts), old['proof'])
    ranks = locate(first, use, old['unit'], data['scene'])
    scope = dict(pairs={k: len(v) for k, v in rows.items()}, counts=s.SIZES,
                 masks={k: int(v.sum()) for k, v in use.items()})
    raw = {f'first__{k}': v for k, v in first.items()}
    for k, v in z.items():
        raw['logit__'+k] = v
    summary = dict(population=scope, risk=report, location=ranks)
    memory.save(out, dict(readout_script=digest(__file__), fit=pin, target=transport.A, d2=memory.D2, clock=s.CLOCK,
                          table=s.EVAL, bridge=s.D3), summary, raw)


if __name__ == '__main__':
    main(*(v if i == 2 else Path(v) for i, v in enumerate(sys.argv[1:])))
