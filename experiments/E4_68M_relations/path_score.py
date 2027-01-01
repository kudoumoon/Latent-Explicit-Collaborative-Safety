"""M43. OUT FIT M35SCORE REFERENCE DENSITY SITE OWNER MODEL SWAPS. CPU only."""
import json
from pathlib import Path
import sys

import numpy as np

from . import action_contrast as ac, aligned_score as sc, consequence_score as cs
from .action_contrast_score import paired
from .leverage import check, digest, load, pinned, seal, OWNER, SEEDS
from .signature_targets import save


def support(prob, valid, binary=False):
    check(prob.shape == (len(valid), 34, valid.shape[1]) and prob.dtype == np.float64
          and prob.min() >= 0 and prob.max() <= 1, 'probability domain')
    if binary:
        check(((prob == 0) | (prob == 1)).all(), 'mean must be binary')
    return (prob > .5) & valid[:, None]


def bracket(low, value, high, name):
    check(low.shape == value.shape == high.shape and (low <= value).all()
          and (value <= high).all(), 'outside envelope '+name)


def extremes(z, arm, valid, ctx, laws, face, arrays):
    check(all((w > 0).all() for w, _ in laws) and (ctx['source'] >= 0).all()
          and ((0 <= ctx['fixed']) & (ctx['fixed'] <= 1)).all(), 'nonmonotone readout')
    rows = []
    for end in ('min', 'max'):
        name = arm+'_'+end
        hit = z[name]
        check(hit.shape == (len(valid), 34, valid.shape[1]) and hit.dtype == bool,
              'bound shape '+name)
        hit = hit & valid[:, None]
        risk, alarm = cs.estimate([hit]*len(SEEDS), ctx['source'], laws, ctx['fixed'], face)
        arrays['own_'+name] = alarm
        rows.append((hit, risk, alarm))
    return rows


def replay(arm, hit, valid, fields, old):
    # M35 archived pointwise gaps for F3 only, but readouts for the full panel.
    gap = old[arm+'_joint_gap']
    check(np.array_equal(hit[:39], (gap < -.001) & valid[:39, None]), 'M35 support')
    for key, value in fields.items():
        check(np.array_equal(value, old[key.replace('_mean', '_joint')]), 'M35 '+key)


def predict(out, z, old, ref, density, pc):
    ids = np.flatnonzero(ref['eligible'])
    valid, fold = ref['valid_site'][ids], ref['fold'][ids]
    check(len(ids) == 162 and np.array_equal(ids[:39], np.arange(39))
          and valid.shape == (162, 1560) and valid.dtype == bool, 'panel')
    arrays = dict(ids=ids, fold=fold, valid=valid)
    for name, value in arrays.items():
        check(np.array_equal(value, z[name]) and np.array_equal(value, old[name]), name)
    arrays['action'] = old['action']
    ctx = sc.sw.context(out, ref, density, arrays)
    prior = ctx['source'].mean(0)
    meta = json.loads((density/'done.json').read_bytes())
    for arm in pc.ARMS:
        own = []
        for seed in SEEDS:
            w, b = cs.sh.read_law(density, meta, f'{arm}_{seed}', ref['fold'])
            own.append((w[ids], b[ids]))
        face = ref[arm+'__hit'][ids].any(-1)
        low, high = extremes(z, arm, valid, ctx, own, face, arrays)
        for mode in pc.MODES:
            name = arm+'_'+mode
            hit = support(z[name], valid, mode == 'mean')
            fields = {name+'_pick': cs.nomination(hit, prior)}
            for prefix, law, base in [('own_', own, face), ('common_', ctx['law'], ctx['face'])]:
                risk, alarm = cs.estimate([hit]*len(SEEDS), ctx['source'], law, ctx['fixed'], base)
                check(np.isfinite(risk).all(), 'risk '+name)
                fields[prefix+name+'_risk'], fields[prefix+name] = risk, alarm
                if prefix == 'own_' and mode != 'mean':
                    for lo, val, hi in zip(low, (hit, risk, alarm), high, strict=True):
                        bracket(lo, val, hi, name)
            if mode == 'mean':
                replay(arm, hit, valid, fields, old)
            arrays.update(fields)
            print('scored', name, flush=True)
    return arrays


def brier(prob, label, component):
    """Only certified rows. Report pooled and class-specific scores."""
    check(prob.shape == label.shape == component.shape and prob.ndim == 1
          and np.isin(label, [0, 1]).all(), 'certified rows')
    pos = label == 0
    error = (prob-pos)**2
    hit = prob > .5

    def report(use):
        p, n = use & pos, use & ~pos
        return dict(positive=int(p.sum()), negative=int(n.sum()),
                    hits=int((p & hit).sum()), wrong=int((n & hit).sum()),
                    brier=float(error[use].mean()),
                    brier_pos=float(error[p].mean()) if p.any() else None,
                    brier_neg=float(error[n].mean()) if n.any() else None)

    groups = {str(g): report(component == g) for g in np.unique(component)}
    macro = {}
    for key in ('brier', 'brier_pos', 'brier_neg'):
        values = [r[key] for r in groups.values() if r[key] is not None]
        macro['macro_'+key] = float(np.mean(values)) if values else None
        macro['components_'+key] = len(values)
    return dict(**report(np.ones_like(pos)), **macro, by_component=groups)


def locations(arrays, z, site, owner, names):
    mask, comp = site['masks_active'], site['component']
    check(mask.sum() == 4065 and np.array_equal(comp, owner['component'][:39])
          and np.array_equal(site['fold'], arrays['fold'][:39])
          and not (mask & ~arrays['valid'][:39]).any(), 'F3 alignment')
    label = cs.classify(mask[:, None], site['lower_m'], site['upper_m'])
    h, a = np.where((label == 0).any(-1))
    rows = np.where(label < 2)
    groups = comp[rows[0]]
    check(len(h) == 90 and len(np.unique(groups)) == 11
          and [(label == j).sum() for j in range(3)] == [4702, 133137, 371], 'local population')
    arrays.update(local_rows=np.column_stack(rows), local_label=label[rows], local_component=groups,
                  top_rows=np.column_stack([h, a]))
    results = {}
    for name in names:
        prob = z[name][:39]
        selected = arrays[name+'_pick'][h, a]
        kind = np.where(selected >= 0, label[h, a, selected], 4)
        arrays[name+'_top'], arrays[name+'_local'] = kind, prob[rows]
        results[name] = dict(**brier(prob[rows], label[rows], groups),
                             top=np.bincount(kind, minlength=5).tolist(),
                             equal_actions=cs.paired_directions(arrays['action'][:39], label, -prob))
        del prob
    return results


def limits(low, high, independent, learned, owner):
    """Relaxation allows a different coupling per action and point."""
    bracket(low, independent, high, 'independent')
    bracket(low, learned, high, 'learned')
    danger, contact = owner['y'], owner['contact']
    labels = dict(danger=danger, free=~(danger | contact), contact=contact)
    variable, error = low != high, independent != danger
    regions = dict(always=low, never=~high, variable=variable, independent_errors=error,
                   cannot_fix=error & ~variable, can_fix=error & variable,
                   still_wrong=error & variable & (learned == independent))
    return {pop+'_'+part: {k: cs.ev.counts(region & keep[:, None] & cols, labels)
                            for k, region in regions.items()}
            for pop, keep in [('all', owner['ids'] >= 0), ('remote', ~owner['linked'])]
            for part, cols in [('all', np.arange(34) >= 0), ('original', np.arange(34) == 0)]}


def changes(arrays, owner, swaps, names):
    pairs = swaps['pairs']
    i, j, a = pairs.T
    check(np.array_equal(swaps['ids'], arrays['ids']) and pairs.shape == (349, 3)
          and np.array_equal(owner['component'][i], owner['component'][j])
          and (a == 0).sum() == 86 and (~owner['linked'][i]).sum() == 180
          and np.array_equal(arrays['action'][i, a], arrays['action'][j, a]), 'swap alignment')
    arrays['pairs'] = pairs
    result = {}
    for prefix in ('own_', 'common_'):
        for name in names:
            arm, mode = name.split('_')
            key = prefix+name
            for ref in (['mean', 'independent', 'average'] if mode == 'learned' else ['mean']):
                result[key+'__'+ref] = paired(arrays[key], arrays[key+'_risk'],
                                               arrays[prefix+arm+'_'+ref], pairs, owner)
    return result


def main(out, fit, oldscore, reference, density, site, owner, model, swaps):
    from . import path_coupling as pc

    key = pinned(out, fit)
    meta = json.loads((fit/'done.json').read_bytes())
    check(meta['script'] == digest(Path(pc.__file__)) and meta['oldfit'] == ac.OLDFIT
          and meta['fit'] == sc.al.c.ir.PINS['fit'] and meta['site'] == sc.al.c.SITE
          and meta['clock'] == sc.al.CLOCK, 'fit identity')
    names = [a+'_'+m for a in pc.ARMS for m in pc.MODES]
    with load(out, fit, key) as z:
        with (load(out, oldscore, ac.OLDSCORE) as old,
              load(out, reference, sc.al.c.ir.PINS['fit']) as ref):
            arrays = predict(out, z, old, ref, density, pc)
        prediction_sha = save(out, 'predictions.npz', **arrays)
        check(pinned(out, site) == sc.al.c.SITE and digest(site/'sites.npz') ==
              json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'site receipt')
        with (load(out, owner, OWNER) as o, load(out, model, sc.al.c.ir.PINS['model']) as m,
              load(out, swaps, sc.SWAPS) as w, np.load(site/'sites.npz') as loc):
            panels = cs.evaluate(arrays, o, m)
            delta = changes(arrays, o, w, names)
            local = locations(arrays, z, loc, o, names)
            bounds = {a: limits(*(arrays['own_'+a+'_'+k] for k in
                                 ('min', 'max', 'independent', 'learned')), o) for a in pc.ARMS}
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha, 'predictions.npz': prediction_sha},
         training=key, oldfit=ac.OLDFIT, oldscore=ac.OLDSCORE, script=digest(Path(__file__)),
         site=sc.al.c.SITE, clock=sc.al.CLOCK, owner=OWNER, model=sc.al.c.ir.PINS['model'],
         transfer=sc.al.c.ir.PINS['fit'], density=sc.al.transfer.PINS['density'], swaps=sc.SWAPS,
         locations=local, panels=panels, changes=delta, bounds=bounds,
         scope='Overlapping development rows. Strict p > 0.5. Brier macro weights nonempty '
               'components equally. Top bins penetrating, separated, ambiguous, other, absent. '
               'Panels vs M23 HY. Changes vs same arm suffix: id, action, new alarm, danger, '
               'contact. Pair changes: dangerous id, legal id, action, now both correct, '
               'component. Own bounds permit inconsistent couplings across points and actions. '
               'Cannot_fix counts forced independent errors. Still_wrong counts variable '
               'independent errors unchanged by learned. Bounds are not policy performance.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
