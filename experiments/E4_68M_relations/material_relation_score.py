"""M48 offline scoring. OUT M48REPLAY M48FIT M46COMBINED OWNER MODEL SWAPS SITE CLOCK M35FIT DATA."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import combined_score as base
from .action_contrast import OLDFIT
from .leverage import check, digest, load, pinned, seal, OWNER
from .signature_targets import save

REFERENCE = '8f8b6601dc0af6a0fde98c9d9e7e76ed04c6e356ce5cf664aeb21b1889de8fa7'
MODES = ('relative', 'absolute', 'centroid')
ARMS = base.ARMS
al = base.sc.al


def stages(arm):
    return ('pre', 'post', 'ties') + (('geo', 'wrong') if arm == 'hy' else ())


def comparisons():
    for arm in ARMS:
        for mode in MODES:
            stem = f'{arm}_{mode}_'
            post = stem+'post'
            yield stem+'pre', arm+'_mirror_pre'
            yield post, arm+'_mirror_post'
            yield post, stem+'pre'
            yield post, 'm23_'+arm
            for stage in stages(arm)[2:]:
                yield stem+stage, post


def predictions(replay, reference, names):
    expected = {f'{a}_{m}_{s}' for a in ARMS for m in MODES for s in stages(a)}
    check(len(names) == len(expected) and set(names) == expected, 'method roster')
    arrays = {k: replay[k] for k in ('ids', 'fold', 'action', 'valid')}
    check(all(np.array_equal(v, reference[k]) for k, v in arrays.items()), 'M46 panel')
    valid = arrays['valid']
    for name in names:
        alarm, risk, pick = [replay[name+s] for s in ('', '_risk', '_pick')]
        check(alarm.shape == risk.shape == pick.shape == (162, 34) and alarm.dtype == bool
              and risk.dtype.kind == 'f' and ((0 <= risk) & (risk <= 1)).all()
              and not ((risk >= .5) & ~alarm).any() and pick.dtype.kind == 'i'
              and ((pick >= -1) & (pick < valid.shape[1])).all()
              and (np.take_along_axis(valid, pick, axis=1) | (pick == -1)).all(), name)
        arrays[name], arrays[name+'_risk'], arrays[name+'_pick'] = alarm, risk, pick
    for name in names:
        pre = name.rsplit('_', 1)[0]+'_pre'
        check((arrays[name] <= arrays[pre]).all()
              and (arrays[name+'_risk'] <= arrays[pre+'_risk']).all(), 'review bound '+name)
    controls = [f'{arm}_mirror_{stage}' for arm in ARMS for stage in ('pre', 'post')]
    for name in controls:
        for suffix in ('', '_risk', '_pick'):
            arrays[name+suffix] = reference[name+suffix]
    return arrays, [*names, *controls]


def motion_groups(rigid):
    check(rigid.shape[1:] == (3, 3, 4) and np.isfinite(rigid).all(), 'rigid transforms')
    turning = np.max(np.abs(rigid[..., :3]-np.eye(3)), axis=(1, 2, 3)) > 1.e-6
    moving = np.max(np.abs(rigid[..., 3]), axis=(1, 2)) > 1.e-6
    return dict(rotating=turning, translation=~turning & moving, static=~turning & ~moving)


def decompose(error, hist, n):
    """Per history and time, average squared 3D norms across active material centres."""
    check(error.shape == (len(hist), 3, 3) and np.isfinite(error).all()
          and np.array_equal(np.unique(hist), np.arange(n)), 'material coverage')
    rows = []
    for h in range(n):
        e = error[hist == h].astype(float)
        mean = e.mean(0)
        relative = np.square(e-mean).sum(-1).mean(0)
        absolute = np.square(e).sum(-1).mean(0)
        centroid = np.square(mean).sum(-1)
        check(np.allclose(relative+centroid, absolute, rtol=1.e-12, atol=1.e-16), 'MSE partition')
        rows.append(np.stack((relative, absolute, centroid), axis=-1))
    return np.stack(rows)


def summarize(rows, component, counts, groups, clearance):
    def report(use):
        means = rows[use].mean((0, 1))
        return dict(histories=int(use.sum()), centres=int(counts[use].sum()),
                    clearance_mm=float(np.average(clearance[use], weights=counts[use])),
                    **dict(zip(MODES, means.tolist(), strict=True)))

    result = {key: report(use) for key, use in groups.items()}
    result['by_component'] = {str(g): report(component == g) for g in np.unique(component)}
    result['macro'] = {key: float(np.mean([r[key] for r in result['by_component'].values()]))
                       for key in (*MODES, 'clearance_mm')}
    return result


def primary(metrics):
    """Paired differences on the 11 independent components. Strict wins only."""
    current = metrics['hy_relative']['by_component']
    check(len(current) == 11, 'F3 components')
    result = {}
    for baseline in ('hy_joint', 'hy_absolute', 'hy_centroid'):
        control = metrics[baseline]['by_component']
        check(control.keys() == current.keys(), 'component alignment')
        per = {g: r['relative']-control[g]['relative'] for g, r in current.items()}
        full = float(np.mean(list(per.values())))
        leave = {g: float(np.mean([v for k, v in per.items() if k != g])) for g in per}
        result[baseline] = dict(delta=full, by_component=per, leave_one=leave,
                                stable=full < 0 and max(leave.values()) < 0)
    return result


def clearance_errors(gap, lo, hi, mask):
    """Per-history mean error over all actions and active sites, in millimetres."""
    check(gap.shape == lo.shape == hi.shape and np.isfinite(gap).all(), 'predicted gaps')
    error = np.maximum(0., np.maximum(lo-gap, gap-hi))
    use = np.broadcast_to(mask[:, None], gap.shape)
    check(np.isfinite(error[use]).all() and (lo[use] <= hi[use]).all(), 'clearance intervals')
    return 1000.*np.where(use, error, 0.).sum((1, 2))/use.sum((1, 2))


def material(arrays, fit, old, loc, obj, score, view):
    mask, rigid = obj['mask'], score['rigid']
    component = arrays['component'][:39]
    check(np.array_equal(mask, loc['masks_active']) and mask.dtype == bool
          and np.array_equal(component, score['component'])
          and np.array_equal(score['code'] > 0, arrays['y'][:39])
          and np.array_equal(score['contact'], arrays['contact'][:39]), 'CLOCK alignment')
    for source in (fit, old):
        check(all(np.array_equal(source[k], arrays[k]) for k in ('ids', 'fold')), 'fit panel')
    groups = motion_groups(rigid)
    check([int(g.sum()) for g in groups.values()] == [16, 10, 13], 'motion roster')
    arrays.update(groups)
    h, s = np.nonzero(mask)
    past = obj['past'][h, :, s]
    current = view.point[h, s, None]
    expected = (rigid[h, ..., :3] @ current[..., None])[..., 0]+rigid[h, ..., 3]
    check(np.allclose(past, expected, atol=1.e-6, rtol=0.), 'material coordinates')
    truth = past-current
    groups = dict(all=np.ones_like(component, bool), without8=component != 8, **groups)
    lo, hi = loc['lower_m'], loc['upper_m']
    results, drift = {}, {}
    for arm in ARMS:
        joint = arm+'_joint'
        ref = old[joint]
        replay = fit[joint]
        check(replay.shape == ref.shape, 'M35 dimensions')
        drift[arm] = float(np.max(np.abs(replay.astype(float)-ref)))
        check(drift[arm] <= 1.e-6, 'M35 replay '+arm)
        for mode in ('joint', *MODES):
            name = arm+'_'+mode
            pred = ref if mode == 'joint' else fit[name]
            check(pred.shape == (162, 3, 1560, 3) and np.isfinite(pred).all(), 'motion '+name)
            rows = decompose(pred[h, :, s]-truth, h, len(mask))
            arrays[name+'_mse'] = rows
            gap = base.sc.sweep(view.point, view.plane, view.action, pred[:39])
            clearance = clearance_errors(gap, lo, hi, mask)
            arrays[name+'_clearance_mm'] = clearance
            results[name] = summarize(rows, component, mask.sum(1), groups, clearance)
    return results, drift


def changes(arrays, owner, swaps):
    pairs, ids, comp = swaps['pairs'], arrays['ids'], owner['component']
    i, j, a = pairs.T
    check(np.array_equal(swaps['ids'], ids) and pairs.shape == (349, 3)
          and np.array_equal(comp[i], comp[j]) and (a == 0).sum() == 86
          and (~owner['linked'][i]).sum() == 180
          and np.array_equal(arrays['action'][i, a], arrays['action'][j, a]), 'swap alignment')
    y, contact = owner['y'], owner['contact']
    arrays.update(pairs=pairs, linked=owner['linked'])
    labels = dict(danger=y, contact=contact, free=~(y | contact))
    strata = dict(without8=comp != 8, f3=ids < 39, other=ids >= 39)
    for k in ('rotating', 'translation', 'static'):
        strata[k] = np.zeros_like(ids, bool)
        strata[k][:39] = arrays[k]
    results = {}
    for name, ref in comparisons():
        pred, before = arrays[name], arrays[ref]
        row = base.paired(pred, arrays[name+'_risk'], before, pairs, owner)
        for pop, keep in strata.items():
            for part, counts in base.subgroup(pred, before, pairs, labels, keep).items():
                row['result'][pop+'_'+part] = counts
        for entry in row['result'].values():
            gained = entry['gained']
            entry['new_errors'] = dict(danger=entry['lost']['danger'], free=gained['free'],
                                       contact=gained['contact'])
        results[name+'__'+ref] = row
    return results


def main(out, replay, fit, reference, owner, model, swaps, site, clock, oldfit, data):
    torch.set_num_threads(3)
    key, training = pinned(out, replay), pinned(out, fit)
    meta = json.loads((replay/'done.json').read_bytes())
    trained = json.loads((fit/'done.json').read_bytes())
    check(trained['script'] == digest(Path(__file__).with_name('material_relation.py'))
          and trained['oldfit'] == OLDFIT and trained['site'] == al.c.SITE
          and trained['clock'] == al.CLOCK, 'training identity')
    check(meta['training'] == training and meta['reference'] == REFERENCE
          and meta['script'] == digest(Path(__file__).with_name('material_replay.py')),
          'replay identity')
    with load(out, replay, key) as z, load(out, reference, REFERENCE) as prev:
        arrays, names = predictions(z, prev, meta['names'])
    ids, public = al.c.ir.public_inputs(data)
    check(np.array_equal(ids, arrays['ids']), 'sensor panel')
    x = {k: v[:39] for k, v in public.items()}
    view = al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    check(np.array_equal(view.action, arrays['action'][:39]), 'sensor actions')
    for folder, pin, files in [(site, al.c.SITE, ['sites.npz']),
                               (clock, al.CLOCK, ['material.npz', 'scoring.npz'])]:
        check(pinned(out, folder) == pin, 'label receipt')
        hashes = json.loads((folder/'done.json').read_bytes())['files']
        check(all(digest(folder/f) == hashes[f] for f in files), 'label files')
    with (load(out, owner, OWNER) as o, load(out, model, base.MODEL) as m,
          load(out, swaps, base.sc.SWAPS) as w, load(out, fit, training) as z,
          load(out, oldfit, OLDFIT) as old, np.load(site/'sites.npz') as loc,
          np.load(clock/'material.npz') as obj, np.load(clock/'scoring.npz') as score):
        for arm in ARMS:
            check(m[arm].shape == (162, 34) and np.isin(m[arm], (0, 1)).all(), 'M23 '+arm)
            arrays['m23_'+arm] = m[arm].astype(bool)
            arrays['m23_'+arm+'_risk'] = m[arm+'_risk']
        panels = base.cs.evaluate(arrays, o, m)
        arrays.update(component=o['component'], y=o['y'], contact=o['contact'])
        local = base.locations(arrays, loc, names)
        metrics, drift = material(arrays, z, old, loc, obj, score, view)
        delta = changes(arrays, o, w)
    contrasts = primary(metrics)
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha}, replay=key, training=training, reference=REFERENCE,
         script=digest(Path(__file__)), owner=OWNER, swaps=base.sc.SWAPS, site=al.c.SITE,
         clock=al.CLOCK, model=base.MODEL, oldfit=OLDFIT, data=al.transfer.wide.DATA,
         panels=panels, changes=delta, locations=local, material=metrics, drift=drift,
         primary=contrasts, stable=all(row['stable'] for row in contrasts.values()),
         components=arrays['component'].tolist(), frames=[24, 36, 42], mse_columns=MODES,
         scope='Development only. M35 joint corresponds to M46 mirror. Panels vs M23 HY. '
               'Changes method__reference: id, action, new alarm, danger, contact. Pair changes: '
               'danger id, legal id, action, now both correct, component. Motion subsets require '
               'both endpoints. Top bins penetrating, separated, ambiguous, other, absent. '
               'F3 mean squared Euclidean error (m^2), active centres within history/time, then '
               'equal frames and histories. Relative removes mean error per history/time. '
               'Centroid is squared mean error. Absolute is their sum. Primary delta and '
               'leave_one: HY relative minus control relative MSE, equal component weights. '
               'Clearance is pre-review distance to SITE interval, averaging action-site rows.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
