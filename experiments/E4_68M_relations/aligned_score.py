"""M35 OUT FIT DATA REFERENCE DENSITY SITE OWNER MODEL PANEL SWAPS M33."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import aligned_consequence as al, consequence_swap as sw, consequence_score as cs
from .leverage import check, load, pinned, digest, seal, SEEDS, OWNER
from .signature_targets import save

SWAPS = '77124572b81cab68b85fc226e54a76310210b0e8c8e693471b497a4dfa543a1d'
MODES = [a+'_'+m for a in al.ARMS for m in al.MODES]


def brackets(source, valid, laws, fixed, face):
    """Outer envelope for arbitrary shared hit sets. Endpoints need not be physical."""
    check(all((w > 0).all() for w, b in laws) and (source >= 0).all(), 'nonmonotone laws')
    hi = np.broadcast_to(valid[:, None], (*fixed.shape, valid.shape[-1]))
    lo = np.zeros_like(hi)
    def alarm(hit):
        return cs.estimate([hit]*len(source), source, laws, fixed, face)[1]
    return alarm(lo), alarm(hi)


def envelope(ctx, case, swaps, labels):
    always, possible = brackets(ctx['source'], case['valid'], ctx['law'], ctx['fixed'], ctx['face'])
    check(not (always & ~possible).any(), 'support bounds')
    results = {}
    for name, sub in [('all', np.arange(34) >= 0), ('original', np.arange(34) == 0)]:
        sides = {}
        for kind, region in [('always', always), ('never', ~possible), ('variable', possible & ~always)]:
            sides[kind] = cs.ev.counts(region & sub, labels)
        results[name] = sides
    i, j, a = swaps['pairs'].T
    initial, hidden = swaps['original'][:, :, 1].astype(bool), swaps['hidden'][:, :, 1].astype(bool)
    conditions = {'all': i >= 0, 'original': a == 0,
                  'remote_original': (a == 0) & ~labels['linked'][i, 0]}
    pairs = {}
    both = initial[:, 0] & ~initial[:, 1]
    allowed = ~always[i, a] & possible[j, a]
    flip = both & ~hidden[:, 0] & hidden[:, 1]
    check(not (flip & ~allowed).any(), 'out of range')
    for name, keep in conditions.items():
        pairs[name] = dict(n=int(keep.sum()), before=int((both & keep).sum()),
                           variable_both=int((keep & both & allowed).sum()),
                           flipped=int((keep & flip).sum()),
                           forced_positive=int((always[i, a][keep]).sum()+always[j, a][keep].sum()),
                           forced_silent=int((~possible[i, a][keep]).sum()+(~possible[j, a][keep]).sum()))
    return dict(labels=results, pairs=pairs), always, possible


def sweep(xyz, plane, action, motion):
    gaps = []
    for start in range(0, len(xyz), 4):
        use = slice(start, start+4)
        vals = [torch.as_tensor(v[use], dtype=torch.float64) for v in [xyz, motion, plane, action]]
        gaps.append(al.mm.clearance(*vals).numpy())
    return np.concatenate(gaps)


def emit(out, fit, data, ref, density, model, z):
    paths = json.loads((fit/'done.json').read_bytes())
    key = pinned(out, fit)
    check(paths['script'] == digest(Path(al.__file__)) and paths['prior'] == al.transfer.PINS['density']
          and paths['site'] == al.c.SITE and paths['clock'] == al.CLOCK
          and paths['fit'] == al.c.ir.PINS['fit'], 'fit identity')
    for n, pin in paths['files'].items():
        check(digest(fit/n) == pin, 'trained parameters')
    ids, x = al.c.ir.public_inputs(data)
    x = {k: v[ids] for k, v in x.items()}
    fold = ref['fold'][ids]
    check(np.array_equal(ids, z['ids']) and np.array_equal(fold, z['fold'])
          and np.array_equal(ids, np.flatnonzero(ref['eligible']))
          and np.array_equal(ids, model['ids']), 'history roster')
    for k in range(4):
        with np.load(fit/f'weights_{k}.npz') as params:
            check(np.array_equal(params['tr'], np.flatnonzero(fold[:39] != k))
                  and np.array_equal(params['inference'], np.flatnonzero(fold == k)), 'train fold')
    ctx = sw.context(out, ref, density, dict(ids=ids))
    v = al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    valid = ref['valid_site'][ids]
    check(not (valid & ~v.valid).any(), 'invalid support')
    prior = ctx['source'].mean(0)
    fields = dict(ids=ids, fold=fold, action=v.action, valid=valid)
    info = json.loads((density/'done.json').read_bytes())
    for arm in al.ARMS:
        own = []
        for s in SEEDS:
            w, b = cs.sh.read_law(density, info, f'{arm}_{s}', ref['fold'])
            own.append((w[ids], b[ids]))
        face = ref[arm+'__hit'][ids].any(-1)
        for mode in al.MODES:
            name = arm+'_'+mode
            gap = sweep(v.point, v.plane, v.action, z[name])
            check(np.isfinite(gap).all(), 'predicted gaps')
            hit = (gap < -.001) & valid[:, None]
            fields[name+'_gap'] = gap[:39]
            fields[name+'_pick'] = cs.nomination(hit, prior)
            for prefix, laws, base in [('own_', own, face), ('common_', ctx['law'], ctx['face'])]:
                risk, alarm = cs.estimate([hit]*len(SEEDS), ctx['source'], laws, ctx['fixed'], base)
                if mode == 'correspond' and prefix == 'own_':
                    check(all(np.array_equal(hit, ref[f'{arm}_{s}_hit'][ids]) for s in SEEDS)
                          and np.array_equal(alarm, ref[arm+'_pair'][ids])
                          and np.allclose(risk, ref[arm+'_risk'][ids], rtol=0., atol=1.e-6),
                          'M18 replay '+arm)
                fields[prefix+name+'_risk'] = risk
                fields[prefix+name] = alarm
            print('scored', name, flush=True)
    return key, fields, ctx


def location_report(arrays, site):
    lo, hi = site['lower_m'], site['upper_m']
    label = cs.classify(site['masks_active'][:, None], lo, hi)
    h, a = np.where((label == 0).any(-1))
    results = {}
    for name in MODES:
        gap = arrays[name+'_gap']
        idx, col, auc = cs.discriminative(gap, label)
        comp = site['component'][idx]
        vec = [float(auc[comp == k].mean()) for k in np.unique(comp)]
        chosen = arrays[name+'_pick'][h, a]
        kind = np.where(chosen >= 0, label[h, a, chosen], 4)
        errors = np.maximum(0., np.maximum(lo-gap, gap-hi))
        check(len(h) == 90 and len(auc) == 84 and len(vec) == 11, 'scored population')
        results[name] = dict(auc=float(auc.mean()), macro=float(np.mean(vec)), by_component=vec,
                             error_mm=1000.*float(errors[label != 3].mean()),
                             hits=int(np.sum((gap < -.001) & (label == 0))),
                             wrong=int(np.sum((gap < -.001) & (label == 1))),
                             top=np.bincount(kind, minlength=5).tolist())
    return results


def assess(arrays, owner, model, panel, old, site):
    for k in ('ids', 'fold', 'valid', 'action'):
        check(np.array_equal(old[k], arrays[k]), 'M33 '+k)
    # Reuse M33's conditional and full-grid scorer without changing the training module.
    results = {}
    for arm in MODES:
        check(arm+'_pick' in arrays, 'missing fields')
    summary = cs.evaluate(arrays, owner, model)
    ids, fold, linked, _, labels, action, length = sw.ev.judge.align(panel, owner)
    comp, group = owner['component'], panel['group']
    swaps = sw.ev.pairs(group, comp, fold, linked, action, labels)
    equal = cs.ev.cs.alternatives(group, labels, action, length)
    _, cross, _ = cs.ev.cs.order.cases(group, labels, length)
    all_scores = {k[:-5]: v for k, v in arrays.items() if k.endswith('_risk')}
    for part, keep in [('all', ids >= 0), ('f3', ids < 39), ('remote', ~linked)]:
        results[part] = cs.ev.ranking(all_scores, keep, group, comp, labels, swaps, equal, cross)
    changes = {}
    for name in all_scores:
        pred = arrays[name]
        for ref in ['own_hy_correspond', 'common_'+name.split('_')[1]+'_correspond']:
            base = arrays[ref]
            for part, use in [('all', np.ones_like(pred)), ('original', np.broadcast_to(
                                  np.arange(34) == 0, pred.shape))]:
                h, a = np.nonzero((pred != base) & use)
                changes[name+'__'+ref+'__'+part] = dict(
                    added=cs.ev.counts(use & pred & ~base, labels),
                    removed=cs.ev.counts(use & ~pred & base, labels),
                    actions=np.column_stack([ids[h], a, pred[h, a], labels['danger'][h, a],
                                             labels['contact'][h, a]]).tolist())
    locations = location_report(arrays, site)
    return summary, results, changes, locations


def main(out, fit, data, reference, density, site, owner, model, panel, swaps, baseline):
    torch.set_num_threads(3)
    with np.load(fit/'cases.npz') as z, load(out, reference, al.c.ir.PINS['fit']) as ref, \
            load(out, model, al.c.ir.PINS['model']) as m:
        key, arrays, ctx = emit(out, fit, data, ref, density, m, z)
        fh = save(out, 'cases.npz', **arrays)
        check(pinned(out, site) == al.c.SITE and digest(site/'sites.npz') ==
              json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'site')
        with load(out, owner, OWNER) as o, load(out, panel, sw.PANEL) as p, \
                load(out, swaps, SWAPS) as pairs, load(out, baseline, sw.SCORE) as old, \
                np.load(site/'sites.npz') as loc:
            panels, ranking, changes, locations = assess(arrays, o, m, p, old, loc)
            labels = dict(danger=o['y'], contact=o['contact'], free=~(o['y'] | o['contact']),
                          linked=o['linked'][:, None])
            bounds, always, possible = envelope(ctx, arrays, pairs, labels)
            for mode in MODES:
                check(not (always & ~arrays['common_'+mode]).any()
                      and not (~possible & arrays['common_'+mode]).any(), 'M18 envelope')
    seal(out, files={'cases.npz': fh}, training=key, site=al.c.SITE, owner=OWNER,
         panel=sw.PANEL, swaps=SWAPS, baseline=sw.SCORE, model=al.c.ir.PINS['model'],
         transfer=al.c.ir.PINS['fit'], density=al.transfer.PINS['density'],
         script=digest(Path(__file__)), scorer=digest(Path(cs.__file__)), bounds=bounds,
         panels=panels, ranking=ranking, changes=changes, locations=locations,
         scope='M18 frozen readouts. Envelope is algebraic. Not a permission signal. '
               'Change rows: history, action, new alert, dangerous, contact.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
