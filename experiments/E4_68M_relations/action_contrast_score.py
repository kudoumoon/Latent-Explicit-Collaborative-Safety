"""M42. OUT FIT M35FIT M35SCORE DATA REFERENCE DENSITY SITE CLOCK OWNER MODEL SWAPS.

Development scoring only. Predictions and full-grid nominations are sealed
before loading material positions, clearance labels or action outcomes.
"""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import aligned_score as sc, consequence_score as cs, material_check as mc
from .contrast_grid import equal_alt
from .leverage import check, digest, load, pinned, seal, OWNER, SEEDS
from .signature_targets import save

ARMS = sc.al.ARMS
MODES = ('joint', 'extra', 'change', 'interaction')
NAMES = [f'{arm}_{mode}' for arm in ARMS for mode in MODES]


def grid(mask, action, component):
    """Rows (history i, history j, site, action a, action b) in canonical order."""
    n = len(mask)
    check(n > 0 and n % 3 == 0 and mask.ndim == 2 and mask.dtype == bool
          and mask.any(1).all() and component.shape == (n,)
          and action.shape == (n, 34, 3) and np.isfinite(action).all(), 'F3 dimensions')
    for field in (mask, action, component):
        check(np.array_equal(field, field[::3].repeat(3, 0)), 'unmatched F3 histories')
    rows = []
    for h in range(0, n, 3):
        pairs = equal_alt(action[h])
        check(pairs.shape == (16, 2), 'equal-length actions')
        sites = np.flatnonzero(mask[h])
        s, a, b = sites.repeat(16), *np.tile(pairs, (len(sites), 1)).T
        for i, j in combinations(range(h, h+3), 2):
            rows.append(np.column_stack((np.full_like(s, i), np.full_like(s, j), s, a, b)))
    return np.concatenate(rows)


def difference(rows, x, opposite=None):
    """Unscaled (i-a minus j-a) minus (i-b minus j-b), in metres."""
    i, j, site, a, b = rows.T
    y = x if opposite is None else opposite
    return (x[i, a, site]-y[j, a, site]) - (y[i, b, site]-x[j, b, site])


def summary(pred, lo, hi, component):
    """Use all rows for both interval distances. Direction requires strict separation."""
    check(pred.shape == lo.shape == hi.shape == component.shape and pred.ndim == 1
          and len(pred) and np.isfinite([pred, lo, hi]).all() and (lo <= hi).all(),
          'invalid interaction')
    error = np.abs(pred-np.clip(pred, lo, hi))*1000.
    zero = np.abs(np.clip(0., lo, hi))*1000.
    strict = (lo > 0.) | (hi < 0.)
    right = ((lo > 0.) & (pred > 0.)) | ((hi < 0.) & (pred < 0.))
    tie = strict & (pred == 0.)

    def report(use):
        n, sign_n = int(use.sum()), int((use & strict).sum())
        correct, ties = int((use & right).sum()), int((use & tie).sum())
        return dict(n=n, mae_mm=float(error[use].mean()), zero_mae_mm=float(zero[use].mean()),
                    sign_n=sign_n, ambiguous=n-sign_n, correct=correct, ties=ties,
                    wrong=sign_n-correct-ties, pred_zero=int((use & (pred == 0.)).sum()))

    parts = {str(g): report(component == g) for g in np.unique(component)}
    return dict(**report(np.ones_like(strict)), by_component=parts,
                macro_mm=float(np.mean([r['mae_mm'] for r in parts.values()])),
                macro_zero_mm=float(np.mean([r['zero_mae_mm'] for r in parts.values()])))


def interactions(arrays, site):
    component = site['component']
    rows = grid(site['masks_active'], arrays['action'][:39], component)
    groups = component[rows[:, 0]]
    check(len(rows) == 4065*16 and len(np.unique(groups)) == 11, 'interaction population')
    lo, hi = site['lower_m'].astype(float), site['upper_m'].astype(float)
    lower, upper = difference(rows, lo, hi), difference(rows, hi, lo)
    arrays.update(contrast_rows=rows, contrast_component=groups, contrast_lo_m=lower,
                  contrast_hi_m=upper)
    results = {}
    for name in NAMES:
        pred = difference(rows, arrays[name+'_gap'])
        arrays[name+'_double_m'] = pred
        results[name] = summary(pred, lower, upper, groups)
    return results


def verify_weights(fit, oldfit, fold):
    for k in range(4):
        name = f'weights_{k}.npz'
        for folder in (fit, oldfit):
            meta = json.loads((folder/'done.json').read_bytes())
            check(digest(folder/name) == meta['files'][name], 'fold checksum')
        with np.load(fit/name) as w, np.load(oldfit/name) as old:
            for col, mask in [('tr', fold[:39] != k), ('te', fold[:39] == k),
                              ('inference', fold == k)]:
                check(np.array_equal(w[col], np.flatnonzero(mask))
                      and np.array_equal(w[col], old[col]), 'fold split '+col)
            for arm in ARMS:
                key = arm+'_joint'
                check(np.array_equal(w[key], old[key]), 'M35 weights '+key)


def predict(out, data, ref, density, fit, oldfit, z, prior_fit, prior_score):
    ids, raw = sc.al.c.ir.public_inputs(data)
    check(np.array_equal(ids[:39], np.arange(39))
          and np.array_equal(ids, np.flatnonzero(ref['eligible'])), 'panel rows')
    fold = ref['fold'][ids]
    verify_weights(fit, oldfit, fold)
    for parent in (z, prior_fit, prior_score):
        check(np.array_equal(parent['ids'], ids) and np.array_equal(parent['fold'], fold),
              'inference order')
    x = {k: v[ids] for k, v in raw.items()}
    for key, val in x.items():
        end = val[:39, 48] if key in ('z', 'pose', 'rgb') else val[:39]
        check(np.array_equal(end, end[::3].repeat(3, 0)), 'terminal '+key)
    view = sc.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    valid = ref['valid_site'][ids]
    check(not (valid & ~view.valid).any() and np.array_equal(valid, prior_score['valid'])
          and np.array_equal(view.action, prior_score['action']), 'M35 geometry')
    ctx = sc.sw.context(out, ref, density, dict(ids=ids))
    prior = ctx['source'].mean(0)
    meta = json.loads((density/'done.json').read_bytes())
    result = dict(ids=ids, fold=fold, action=view.action, valid=valid)
    for arm in ARMS:
        face = ref[arm+'__hit'][ids].any(-1)
        own = []
        for seed in SEEDS:
            w, b = cs.sh.read_law(density, meta, f'{arm}_{seed}', ref['fold'])
            own.append((w[ids], b[ids]))
        for mode in MODES:
            name = arm+'_'+mode
            motion = z[name]
            check(motion.shape == (len(ids), 3, 1560, 3) and np.isfinite(motion).all(),
                  'motion '+name)
            if mode == 'joint':
                check(np.array_equal(motion, prior_fit[name]), 'M35 motion '+name)
            gap = sc.sweep(view.point, view.plane, view.action, motion)
            check(np.isfinite(gap).all(), 'clearance '+name)
            hit = (gap < -.001) & valid[:, None]
            fields = {name+'_gap': gap[:39].copy(), name+'_pick': cs.nomination(hit, prior)}
            for prefix, law, base in [('own_', own, face), ('common_', ctx['law'], ctx['face'])]:
                risk, alarm = cs.estimate([hit]*len(SEEDS), ctx['source'], law, ctx['fixed'], base)
                check(np.isfinite(risk).all(), 'risk '+name)
                fields[prefix+name+'_risk'], fields[prefix+name] = risk, alarm
            if mode == 'joint':
                for key, value in fields.items():
                    check(np.array_equal(value, prior_score[key]), 'M35 replay '+key)
            result.update(fields)
            print('scored', name, flush=True)
    return result, view.point[:39]


def locations(arrays, z, point, obj, site, owner):
    mask, component = site['masks_active'], site['component']
    check(np.array_equal(mask, obj['mask']) and mask.sum() == 4065
          and np.array_equal(component, owner['component'][:39])
          and np.array_equal(site['fold'], arrays['fold'][:39])
          and not (mask & ~arrays['valid'][:39]).any(), 'F3 material alignment')
    lo, hi = site['lower_m'], site['upper_m']
    label = cs.classify(mask[:, None], lo, hi)
    h, a = np.where((label == 0).any(-1))
    r, s = np.nonzero(mask)
    offset = obj['past'][r, :, s]-point[r, s, None]
    arrays.update(hist=r, site=s, component=component[r])
    groups = np.unique(component)
    check(len(h) == 90 and len(groups) == 11
          and [(label == j).sum() for j in range(3)] == [4702, 133137, 371], 'site populations')
    results = {}
    for name in NAMES:
        gap = arrays[name+'_gap']
        rows, _, auc = cs.discriminative(gap, label)
        check(len(auc) == 84 and np.array_equal(np.unique(component[rows]), groups), 'AUC panel')
        vec = [float(auc[component[rows] == g].mean()) for g in groups]
        pick = arrays[name+'_pick'][h, a]
        kind = np.where(pick >= 0, label[h, a, pick], 4)
        err = np.maximum(0., np.maximum(lo-gap, gap-hi))
        dist = np.linalg.norm(z[name][r, :, s].astype(float)-offset, axis=-1)*1000.
        check(dist.shape == (4065, 3) and np.isfinite(dist).all(), 'material positions')
        arrays[name+'_dist'] = dist
        arrays[name+'_error'] = err[r, :, s].mean(1)*1000.
        pos = [float(dist[component[r] == g].mean()) for g in groups]
        results[name] = dict(auc=float(auc.mean()), macro=float(np.mean(vec)), by_component=vec,
                             error_mm=1000.*float(err[label != 3].mean()),
                             hits=int(np.sum((gap < -.001) & (label == 0))),
                             wrong=int(np.sum((gap < -.001) & (label == 1))),
                             top=np.bincount(kind, minlength=5).tolist(),
                             position_mm=float(dist.mean()), macro_position_mm=float(np.mean(pos)),
                             frame_mm=dist.mean(0).tolist(), position_by_component_mm=pos)
    for name in NAMES:
        ref = name.split('_')[0]+'_joint'
        results[name]['delta'] = mc.joint_delta(
            (arrays[name+'_dist']-arrays[ref+'_dist']).mean(1),
            arrays[name+'_error']-arrays[ref+'_error'])
    return results


def paired(pred, risk, base, pairs, owner):
    """Each row has one dangerous and one legal history for the same action."""
    result = mc.alarms(pred, base, pairs, owner)
    i, j, a = pairs.T
    u, v = pred[i, a], pred[j, a]
    before, after = base[i, a] & ~base[j, a], u & ~v
    ids, linked = owner['ids'], owner['linked']
    flip = before != after
    result['pair_changes'] = np.column_stack(
        (ids[i], ids[j], a, after, owner['component'][i]))[flip].tolist()
    d = risk[i, a]-risk[j, a]
    for pop, use in [('all', i >= 0), ('remote', ~linked[i])]:
        for part, keep in [('all', use), ('original', use & (a == 0))]:
            entry = result['result'][pop+'_'+part]
            entry.update(reversed=int((keep & ~u & v).sum()), silent=int((keep & ~u & ~v).sum()),
                         both_alert=int((keep & u & v).sum()), rank_right=int((keep & (d > 0)).sum()),
                         rank_ties=int((keep & (d == 0)).sum()))
    return result


def changes(arrays, owner, swaps):
    pairs = swaps['pairs']
    i, j, a = pairs.T
    check(np.array_equal(swaps['ids'], arrays['ids']) and pairs.shape == (349, 3)
          and np.array_equal(owner['component'][i], owner['component'][j])
          and (a == 0).sum() == 86 and (~owner['linked'][i]).sum() == 180
          and np.array_equal(arrays['action'][i, a], arrays['action'][j, a]), 'swap alignment')
    arrays['pairs'] = pairs
    results = {}
    for prefix in ('own_', 'common_'):
        for name in NAMES:
            key = prefix+name
            ref = prefix+name.split('_')[0]+'_joint'
            results[key] = paired(arrays[key], arrays[key+'_risk'], arrays[ref], pairs, owner)
    return results


def main(out, fit, oldfit, oldscore, data, reference, density, site, clock, owner, model, swaps):
    from . import action_contrast as ac

    torch.set_num_threads(3)
    key = pinned(out, fit)
    meta = json.loads((fit/'done.json').read_bytes())
    check(meta['script'] == digest(Path(ac.__file__)) and meta['oldfit'] == ac.OLDFIT
          and meta['fit'] == sc.al.c.ir.PINS['fit'] and meta['prior'] == sc.al.transfer.PINS['density']
          and meta['site'] == sc.al.c.SITE and meta['clock'] == sc.al.CLOCK, 'training identity')
    for folder, code, name in [(site, sc.al.c.SITE, 'sites.npz'), (clock, sc.al.CLOCK, 'material.npz')]:
        check(pinned(out, folder) == code and digest(folder/name) ==
              json.loads((folder/'done.json').read_bytes())['files'][name], 'label hash')
    with (load(out, fit, key) as z, load(out, oldfit, ac.OLDFIT) as old,
          load(out, oldscore, ac.OLDSCORE) as baseline,
          load(out, reference, sc.al.c.ir.PINS['fit']) as ref):
        arrays, point = predict(out, data, ref, density, fit, oldfit, z, old, baseline)
        # Persist the complete label-free inference before opening evaluation truth.
        prediction_sha = save(out, 'predictions.npz', **arrays)
        with (load(out, owner, OWNER) as o, load(out, model, sc.al.c.ir.PINS['model']) as m,
              load(out, swaps, sc.SWAPS) as w, np.load(site/'sites.npz') as loc,
              np.load(clock/'material.npz') as obj):
            panels = cs.evaluate(arrays, o, m)
            delta = changes(arrays, o, w)
            local = locations(arrays, z, point, obj, loc, o)
            contrasts = interactions(arrays, loc)
            components = np.unique(loc['component']).tolist()
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha, 'predictions.npz': prediction_sha},
         training=key, oldfit=ac.OLDFIT, oldscore=ac.OLDSCORE,
         script=digest(Path(__file__)), site=sc.al.c.SITE, clock=sc.al.CLOCK, owner=OWNER,
         model=sc.al.c.ir.PINS['model'], transfer=sc.al.c.ir.PINS['fit'],
         density=sc.al.transfer.PINS['density'], swaps=sc.SWAPS, components=components,
         interactions=contrasts, locations=local, panels=panels, changes=delta,
         scope='F3 raw double difference, equal-length alternatives. Macro averages components. '
               'Ties count zero predictions on strict rows. Location bins are penetrating, '
               'separated, ambiguous, other, absent. Delta rows position, cols absolute clearance, '
               'in decrease/equal/increase order. Panel changes vs M23 HY. Separate changes vs '
               'same-arm joint: id, action, new alarm, danger, contact. Pair changes: dangerous '
               'id, legal id, action, now both correct, component. Overlapping development rows.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
