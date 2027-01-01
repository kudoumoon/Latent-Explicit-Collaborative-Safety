"""M45. OUT FIT M35FIT M35SCORE DATA REFERENCE DENSITY SITE CLOCK OWNER MODEL SWAPS."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import action_contrast as ac, aligned_score as sc, consequence_score as cs, turn_probe
from .action_contrast_score import paired
from .leverage import check, digest, load, pinned, seal, OWNER, SEEDS
from .signature_targets import save


def rotation(matrix, n, mirror=False):
    check(matrix.shape == (n, 3, 3, 3) and np.isfinite(matrix).all()
          and np.max(np.abs(matrix @ matrix.swapaxes(-1, -2)-np.eye(3))) < 1.e-6
          and (np.linalg.det(matrix) > 0).all(), 'proper rotations')
    if mirror:
        check((matrix == np.eye(3)).all(), 'mirror must be identity')


def angle_deg(pred, target):
    """SO(3) geodesic distance. atan2 also resolves small nonzero errors."""
    relative = pred @ target.swapaxes(-1, -2)
    skew = relative-relative.swapaxes(-1, -2)
    sine = np.linalg.norm(skew, axis=(-2, -1))/np.sqrt(2.)
    cosine = np.trace(relative, axis1=-2, axis2=-1)-1.
    return np.degrees(np.arctan2(sine, cosine))


def replay(fields, baseline):
    for key, value in fields.items():
        check(np.array_equal(value, baseline[key.replace('_mirror', '_joint')]), 'M35 '+key)


def predict(out, data, ref, density, z, old, baseline, tf):
    ids, raw = sc.al.c.ir.public_inputs(data)
    check(len(ids) == 162 and np.array_equal(ids[:39], np.arange(39))
          and np.array_equal(ids, np.flatnonzero(ref['eligible'])), 'panel')
    fold, valid = ref['fold'][ids], ref['valid_site'][ids]
    for parent in (z, old, baseline):
        check(np.array_equal(parent['ids'], ids) and np.array_equal(parent['fold'], fold),
              'inference order')
    x = {k: v[ids] for k, v in raw.items()}
    view = sc.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    check(valid.shape == (162, 1560) and valid.dtype == bool and not (valid & ~view.valid).any()
          and np.array_equal(valid, z['valid']) and np.array_equal(valid, baseline['valid'])
          and np.array_equal(view.action, baseline['action']), 'M35 geometry')
    arrays = dict(ids=ids, fold=fold, valid=valid, action=view.action)
    ctx = sc.sw.context(out, ref, density, arrays)
    prior = ctx['source'].mean(0)
    meta = json.loads((density/'done.json').read_bytes())
    for arm in tf.ARMS:
        motion = old[arm+'_joint'].astype(float)
        check(motion.shape == (len(ids), 3, 1560, 3) and np.isfinite(motion).all(), 'M35 motion')
        face = ref[arm+'__hit'][ids].any(-1)
        own = []
        for seed in SEEDS:
            w, b = cs.sh.read_law(density, meta, f'{arm}_{seed}', ref['fold'])
            own.append((w[ids], b[ids]))
        for mode in tf.MODES:
            name = arm+'_'+mode
            matrix = z[name]
            rotation(matrix, len(ids), mode == 'mirror')
            delta = turn_probe.rotate(motion, matrix, valid)
            gap = sc.sweep(view.point, view.plane, view.action, delta)
            check(np.isfinite(gap).all(), 'clearance '+name)
            hit = (gap < -.001) & valid[:, None]
            fields = {name+'_gap': gap[:39].copy(), name+'_pick': cs.nomination(hit, prior)}
            for prefix, law, base in [('own_', own, face), ('common_', ctx['law'], ctx['face'])]:
                risk, alarm = cs.estimate([hit]*len(SEEDS), ctx['source'], law, ctx['fixed'], base)
                check(np.isfinite(risk).all(), 'risk '+name)
                fields[prefix+name+'_risk'], fields[prefix+name] = risk, alarm
            if mode == 'mirror':
                replay(fields, baseline)
            arrays.update(fields)
            arrays[name+'_rotation'] = matrix
            print('scored', name, flush=True)
    return arrays, view.point[:39]


def subgroup(pred, base, pairs, labels, keep):
    """Report both endpoints only when both histories belong to the subgroup."""
    i, j, a = pairs.T
    rows = {}
    for part, cols in [('all', np.arange(34) >= 0), ('original', np.arange(34) == 0)]:
        use = keep[:, None] & cols
        region = keep[i] & keep[j] & cols[a]
        before = base[i, a] & ~base[j, a]
        after = pred[i, a] & ~pred[j, a]
        rows[part] = dict(population=cs.ev.counts(use, labels), alarms=cs.ev.counts(use & pred, labels),
                          gained=cs.ev.counts(use & pred & ~base, labels),
                          lost=cs.ev.counts(use & ~pred & base, labels),
                          pairs=int(region.sum()), both=int((region & after).sum()),
                          fixed_pairs=int((region & after & ~before).sum()),
                          broken_pairs=int((region & before & ~after).sum()))
    return rows


def changes(arrays, owner, swaps, names):
    pairs = swaps['pairs']
    i, j, a = pairs.T
    comp = owner['component']
    check(np.array_equal(swaps['ids'], arrays['ids']) and pairs.shape == (349, 3)
          and np.array_equal(comp[i], comp[j]) and (a == 0).sum() == 86
          and (~owner['linked'][i]).sum() == 180
          and np.array_equal(arrays['action'][i, a], arrays['action'][j, a]), 'swap alignment')
    arrays.update(pairs=pairs, component=comp)
    labels = dict(danger=owner['y'], contact=owner['contact'],
                  free=~(owner['y'] | owner['contact']))
    f3 = arrays['ids'] < 39
    turn = np.zeros_like(f3)
    turn[f3] = arrays['rotating']
    strata = dict(without8=comp != 8, f3=f3, other=~f3, rotating=turn, negative=f3 & ~turn)
    result = {}
    for name in names:
        key = 'own_'+name
        pred = arrays[key]
        base = arrays['own_'+name.split('_')[0]+'_mirror']
        row = paired(pred, arrays[key+'_risk'], base, pairs, owner)
        for pop, keep in strata.items():
            for part, counts in subgroup(pred, base, pairs, labels, keep).items():
                row['result'][pop+'_'+part] = counts
        result[key] = row
    return result


def local_report(gap, pick, action, labels, lo, hi, angle, dist, hist, component, rotating):
    h, a = np.where((labels == 0).any(-1))
    chosen = pick[h, a]
    kind = np.where(chosen >= 0, labels[h, a, chosen], 4)
    rows, _, auc = cs.discriminative(gap, labels)
    groups = np.unique(component)
    check(len(h) == 90 and len(auc) == 84 and len(groups) == 11, 'F3 populations')
    error = 1000.*np.maximum(0., np.maximum(lo-gap, gap-hi))
    hit = gap < -.001

    def report(use):
        sites = use[:, None, None] & (labels != 3)
        return dict(n=int(use.sum()), angle_deg=float(angle[use].mean()),
                    frame_deg=angle[use].mean(0).tolist(), position_mm=float(dist[use[hist]].mean()),
                    error_mm=float(error[sites].mean()), positive=int((sites & (labels == 0)).sum()),
                    negative=int((sites & (labels == 1)).sum()),
                    hits=int((sites & hit & (labels == 0)).sum()),
                    wrong=int((sites & hit & (labels == 1)).sum()),
                    top=np.bincount(kind[use[h]], minlength=5).tolist(),
                    auc=float(auc[use[rows]].mean()) if use[rows].any() else None,
                    equal_actions=cs.paired_directions(action[use], labels[use], gap[use]))

    parts = {str(g): report(component == g) for g in groups}
    return dict(**report(np.ones(len(component), bool)), by_component=parts,
                macro_error_mm=float(np.mean([v['error_mm'] for v in parts.values()])),
                rotating=report(rotating), negative_control=report(~rotating),
                without8=report(component != 8))


def teacher_check(point, past, mask, inverse, rotating):
    """Compare the fit convention with the independently verified M44 chord."""
    from . import turn_fit as tf

    q, p = tf.centred_targets(point, past, mask, np.arange(len(mask)))
    error = np.linalg.norm(q @ inverse.swapaxes(-1, -2)-p, axis=(-1,-2))
    check(np.isfinite(error).all() and error.max() < 1.e-5, 'M44 rotation direction')
    return error


def locations(arrays, old, point, obj, score, site, owner, names):
    mask, comp = obj['mask'], site['component']
    affine, truth, contact = score['rigid'], score['code'], score['contact']
    check(mask.sum() == 4065 and np.array_equal(mask, site['masks_active'])
          and not (mask & ~arrays['valid'][:39]).any()
          and np.array_equal(comp, owner['component'][:39])
          and np.array_equal(owner['y'][:39], truth > 0)
          and np.array_equal(owner['contact'][:39], contact)
          and np.array_equal(site['fold'], arrays['fold'][:39]), 'F3 alignment')
    past = obj['past']
    inverse = turn_probe.verify(point, past, affine, mask)
    rotation(inverse, 39)
    rotating = np.max(np.abs(affine[..., :3]-np.eye(3)), axis=(1, 2, 3)) > 1.e-6
    check(rotating.sum() == 16 and rotating.reshape(-1, 3).any(1).sum() == 8, 'rotation roster')
    arrays['teacher_residual'] = teacher_check(point, past, mask, inverse, rotating)
    lo, hi = site['lower_m'], site['upper_m']
    labels = cs.classify(mask[:, None], lo, hi)
    check([(labels == j).sum() for j in range(3)] == [4702, 133137, 371], 'site counts')
    r, s = np.nonzero(mask)
    target = np.einsum('ntij,ntj->nti', inverse[r], past[r, :, s]-point[r, s, None])
    arrays.update(hist=r, site=s, rotating=rotating, truth=truth, contact=contact)
    reports = {}
    motions = {a: old[a+'_joint'][r, :, s].astype(float) for a in ac.ARMS}
    for name in names:
        matrix = arrays[name+'_rotation'][:39]
        angle = angle_deg(matrix, inverse)
        chord = np.einsum('ntij,ntj->nti', matrix[r], motions[name.split('_')[0]])
        dist = 1000.*np.linalg.norm(chord-target, axis=-1)
        arrays[name+'_dist'], arrays[name+'_angle_deg'] = dist, angle
        reports[name] = local_report(arrays[name+'_gap'], arrays[name+'_pick'][:39],
                                     arrays['action'][:39], labels, lo, hi, angle, dist, r,
                                     comp, rotating)
    return reports


def main(out, fit, oldfit, oldscore, data, reference, density, site, clock, owner, model, swaps):
    from . import turn_fit as tf

    torch.set_num_threads(3)
    key = pinned(out, fit)
    meta = json.loads((fit/'done.json').read_bytes())
    pins = dict(oldfit=ac.OLDFIT, oldscore=ac.OLDSCORE, fit=sc.al.c.ir.PINS['fit'],
                density=sc.al.transfer.PINS['density'], site=sc.al.c.SITE, clock=sc.al.CLOCK)
    check(meta['script'] == digest(Path(tf.__file__)) and all(meta[k] == v for k, v in pins.items())
          and tuple(tf.ARMS) == tuple(ac.ARMS) and 'mirror' in tf.MODES, 'training identity')
    names = [a+'_'+m for a in tf.ARMS for m in tf.MODES]
    with load(out, oldfit, ac.OLDFIT) as old:
        with (load(out, fit, key) as z, load(out, oldscore, ac.OLDSCORE) as baseline,
              load(out, reference, pins['fit']) as ref):
            arrays, point = predict(out, data, ref, density, z, old, baseline, tf)
        prediction_sha = save(out, 'predictions.npz', **arrays)
        for folder, pin, files in [(site, pins['site'], ['sites.npz']),
                                   (clock, pins['clock'], ['material.npz', 'scoring.npz'])]:
            check(pinned(out, folder) == pin, 'label receipt')
            info = json.loads((folder/'done.json').read_bytes())
            for file in files:
                check(digest(folder/file) == info['files'][file], 'label hash '+file)
        with (load(out, owner, OWNER) as o, load(out, model, sc.al.c.ir.PINS['model']) as m,
              load(out, swaps, sc.SWAPS) as w, np.load(site/'sites.npz') as loc,
              np.load(clock/'material.npz') as obj, np.load(clock/'scoring.npz') as score):
            panels = cs.evaluate(arrays, o, m)
            local = locations(arrays, old, point, obj, score, loc, o, names)
            delta = changes(arrays, o, w, names)
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha, 'predictions.npz': prediction_sha},
         training=key, script=digest(Path(__file__)), owner=OWNER, swaps=sc.SWAPS,
         model=sc.al.c.ir.PINS['model'], transfer=pins['fit'], oldfit=pins['oldfit'],
         oldscore=pins['oldscore'], density=pins['density'], site=pins['site'], clock=pins['clock'],
         panels=panels, changes=delta, locations=local, rotating=np.flatnonzero(arrays['rotating']).tolist(),
         components=arrays['component'].tolist(), teacher_max_residual=float(arrays['teacher_residual'].max()),
         scope='Development only. Panels vs M23 HY. Own changes vs same-arm mirror: id, action, '
               'new alarm, danger, contact. Pair changes: dangerous id, legal id, action, now '
               'both correct, component. F3 SO(3) degrees and endpoint mm vs inverse rigid '
               'extrapolation at lags 24,12,6. Top bins penetrating, separated, ambiguous, '
               'other, absent. Local error is distance to clearance interval.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
