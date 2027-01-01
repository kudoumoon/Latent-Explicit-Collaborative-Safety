"""M44 scoring only. OUT DATA M35FIT M35SCORE TRANSFER DENSITY CLOCK SITE OWNER SWAPS."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import action_contrast as ac, aligned_score as sc, material_sweep
from .leverage import check, digest, load, pinned, seal, OWNER, SEEDS
from .signature_targets import save


def rotate(delta, matrix, mask):
    check(delta.shape == (*mask.shape[:1], 3, mask.shape[1], 3)
          and matrix.shape == (len(mask), 3, 3, 3) and mask.dtype == bool, 'shape')
    rotated = np.einsum('htij,htnj->htni', matrix, delta)
    return np.where(mask[:, None, :, None], rotated, delta)


def verify(point, past, affine, mask):
    rotation = affine[..., :3]
    inverse = np.linalg.inv(rotation)
    check(np.isfinite(inverse).all() and np.max(np.abs(inverse-rotation.swapaxes(-1,-2))) < 1.e-6,
          'rigid matrix')
    delta = past-point[:, None]
    forward = rotate(delta, inverse, mask)
    for i, m in enumerate(mask):
        p = point[i, m]
        old = past[i][:, m].transpose(1, 0, 2)
        paths = material_sweep.postulates(p, old, affine[i])
        for name, offsets in [('mirror', delta), ('rigid', forward)]:
            future = p[:, None]-offsets[i][::-1, m].transpose(1, 0, 2)
            check(np.max(np.abs(future-paths[name][:, 1:])) < 2.e-6, 'true chord '+name)
    return inverse


def metrics(gap, hit, pick, risk, alarm, base, active, lo, hi, truth, contact,
            rotating, component, action, pairs, face, fixed):
    labels = sc.cs.classify(active[:, None], lo, hi)
    kind = np.where(pick < 0, 4, np.take_along_axis(labels, pick[..., None], -1)[..., 0])
    affected = (labels == 0).any(-1)
    error = 1000*np.maximum(0., np.maximum(lo-gap, gap-hi))
    danger = truth >= 2
    stop = (np.linalg.norm(action, axis=-1) == 0)
    check((stop.sum(1) == 1).all() and not stop[:, 0].any(), 'single stop')
    request = np.arange(34) == 0
    slices = dict(all=np.ones_like(alarm), original=request, stop=stop, extra=~stop & ~request,
                  rotating=rotating[:, None], negative=~rotating[:, None])
    for g in np.unique(component[rotating]):
        slices['group_'+str(g)] = ((component == g) & rotating)[:, None]
    rows = {}
    for name, use in slices.items():
        selected = use & (labels != 3).any(-1)
        region = (labels != 3) & selected[..., None]
        a = affected & use
        i, j, k = pairs.T
        paired = np.broadcast_to(use, alarm.shape)[i, k] & np.broadcast_to(use, alarm.shape)[j, k]
        classes = {'fixed': truth == 1, 'active': truth == 2, 'dual': truth == 3,
                   'contact': contact, 'free': (truth == 0) & ~contact}
        counts = {}
        for role, scope in classes.items():
            where = use & scope
            counts[role] = [int((where & x).sum()) for x in
                            (True, alarm, alarm & ~base, base & ~alarm)]
        rows[name] = dict(counts=counts, top=int((a & (kind == 0)).sum()), available=int(a.sum()),
                          hits=int((region & hit & (labels == 0)).sum()),
                          wrong=int((region & hit & (labels == 1)).sum()),
                          mae_mm=float(error[region].mean()) if region.any() else None,
                          pairs=int(paired.sum()), both=int((paired & alarm[i,k] & ~alarm[j,k]).sum()),
                          active_only_missed=int((use & danger & ~alarm & (truth == 2)).sum()))
    h, a = np.nonzero(alarm != base)
    rows['changes'] = np.column_stack((h, a, truth[h,a], contact[h,a], alarm[h,a],
                                      component[h])).tolist()
    rows['covered'] = dict(face=int((face & (risk < .5)).sum()), fixed=int((fixed >= .5).sum()))
    return rows


def main(out, data, fit, oldscore, reference, density, clock, site, owner, swaps):
    torch.set_num_threads(3)
    ids, public = sc.al.c.ir.public_inputs(data)
    check(np.array_equal(ids[:39], np.arange(39)), 'F3')
    view = {k: v[:39] for k, v in public.items()}
    source = sc.al.c.ray.estimate(dict(view, valid=view['z'] > 0))
    for root, pin, names in [(clock, sc.al.CLOCK, ['material.npz', 'scoring.npz']),
                             (site, sc.al.c.SITE, ['sites.npz'])]:
        check(pinned(out, root) == pin, 'input')
        meta = json.loads((root/'done.json').read_bytes())
        for name in names:
            check(digest(root/name) == meta['files'][name], 'evaluation hash')
    with (np.load(clock/'material.npz') as obj, np.load(clock/'scoring.npz') as score,
          np.load(site/'sites.npz') as loc, load(out, owner, OWNER) as o,
          load(out, swaps, sc.SWAPS) as sw):
        mask, affine, truth = obj['mask'], score['rigid'], score['code']
        contact, comp = o['contact'][:39], o['component'][:39]
        check(np.array_equal(o['ids'], ids) and np.array_equal(sw['ids'], ids)
              and np.array_equal(o['y'][:39], truth > 0) and np.array_equal(contact, score['contact'])
              and np.array_equal(comp, loc['component']) and np.array_equal(mask, loc['masks_active'])
              and not (contact & (truth > 0)).any(), 'scoring rows')
        lo, hi = loc['lower_m'], loc['upper_m']
        pairs = sw['pairs']
        pairs = pairs[(pairs[:, :2] < 39).all(1)]
        check(len(pairs) == 90, 'F3 reversal pairs')
        inverse = verify(source.point, obj['past'], affine, mask)
    rotation = affine[..., :3]
    rotating = np.max(np.abs(rotation-np.eye(3)), axis=(1,2,3)) > 1.e-6
    check(rotating.sum() == 16 and np.any(rotating.reshape(-1,3), 1).sum() == 8, 'rotation roster')
    results, arrays = {}, dict(rotating=rotating, component=comp, truth=truth, contact=contact,
                               pairs=pairs, mask=mask)
    with (load(out, fit, ac.OLDFIT) as z, load(out, oldscore, ac.OLDSCORE) as old,
          load(out, reference, sc.al.c.ir.PINS['fit']) as ref):
        check(np.array_equal(z['ids'], ids) and np.array_equal(old['ids'], ids), 'panel')
        ctx = sc.sw.context(out, ref, density, dict(ids=ids[:39]))
        meta = json.loads((density/'done.json').read_bytes())
        valid = ref['valid_site'][:39]
        check((valid | ~mask).all(), 'active support')
        for arm in sc.al.ARMS:
            face = ref[arm+'__hit'][:39].any(-1)
            laws = []
            for seed in SEEDS:
                w, b = sc.cs.sh.read_law(density, meta, f'{arm}_{seed}', ref['fold'])
                laws.append((w[:39], b[:39]))
            for mode in ('joint', 'correspond'):
                key = arm+'_'+mode
                motion = z[key][:39].astype(float)
                base = old['own_'+key][:39]
                for label, matrix, region in [('mirror', None, mask), ('active', inverse, mask),
                                                ('reverse', rotation, mask),
                                                ('global', inverse, valid), ('back', rotation, valid)]:
                    name = key+'_'+label
                    delta = motion if matrix is None else rotate(motion, matrix, region)
                    gap = sc.sweep(source.point, source.plane, source.action, delta)
                    hit = (gap < -.001) & valid[:, None]
                    pick = sc.cs.nomination(hit, ctx['source'].mean(0))
                    risk, alarm = sc.cs.estimate([hit]*len(SEEDS), ctx['source'], laws,
                                                 ctx['fixed'], face)
                    check(np.isfinite(gap).all() and np.isfinite(risk).all(), 'finite')
                    if matrix is None:
                        for value, target in [(gap, key+'_gap'), (pick, key+'_pick'),
                                              (risk, 'own_'+key+'_risk'), (alarm, 'own_'+key)]:
                            check(np.array_equal(value, old[target][:39]), 'mirror '+target)
                    check(np.array_equal(alarm[~rotating], base[~rotating]) and
                          np.max(np.abs(gap[~rotating]-old[key+'_gap'][~rotating])) < 2.e-6,
                          'translation or stationary changed')
                    local = gap.transpose(0,2,1)[mask]
                    if label in ('global','back'):
                        refname = 'active' if label == 'global' else 'reverse'
                        check(np.array_equal(local, arrays[key+'_'+refname+'_gap']), 'locality')
                    arrays.update({name+'_gap': local, name+'_pick': pick, name+'_risk': risk,
                                   name+'_alarm': alarm, name+'_support': hit.sum(-1)})
                    results[name] = metrics(gap, hit, pick, risk, alarm, base, mask, lo, hi,
                                            truth, contact, rotating, comp, source.action, pairs,
                                            face, ctx['fixed'])
                    print(name, results[name]['changes'], flush=True)
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha}, script=digest(Path(__file__)), oldfit=ac.OLDFIT,
         oldscore=ac.OLDSCORE, transfer=sc.al.c.ir.PINS['fit'], density=sc.al.transfer.PINS['density'],
         owner=OWNER, swaps=sc.SWAPS, clock=sc.al.CLOCK, site=sc.al.c.SITE, reports=results,
         rotating=np.flatnonzero(rotating).tolist(),
         scope='Privileged F3 scoring. Counts: total, alarm, gained, lost. Changes: history, slot, '
               'code, contact, new alarm, component. Rotating pairs require both endpoints rotating.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
