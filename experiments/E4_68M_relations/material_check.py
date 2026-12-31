"""M35b. Offline, read-only audit. OUT FIT SCORE DATA CLOCK SITE OWNER SWAPS F3."""
import json
from pathlib import Path
import sys

import numpy as np

from . import aligned_score as sc, arm_truth, material_targets as mt
from .leverage import check, load, digest, pinned, seal, OWNER
from .signature_targets import save


def exposure(root, x, mask, past):
    pack = mt.Pack(root)
    result = np.full(past.shape[:-1], -1, np.int8)
    for h, (prefix, key, _) in enumerate(mt._roster(pack, x['action'][:39])):
        base = prefix[:-len('scoring/')]
        rows = pack.read(base+'metadata/lineage.json')['histories']
        obs, = (base+r['observation_path']+'/' for r in rows if r['history_key'] == key)
        with pack.member(prefix+'object_poses/'+key+'.npz') as f, np.load(f) as z:
            actor = z['active_id'].item()
        with pack.member(prefix+'instance_masks/'+key+'.npz') as f, np.load(f) as z:
            instance = z['instance']
        with pack.member(obs+'depth/frames.npy') as f:
            depth = np.load(f, allow_pickle=False)
        with pack.member(obs+'valid_mask/frames.npy') as f:
            valid = np.load(f, allow_pickle=False)
        z = np.where(valid, depth, 0.)
        check(np.array_equal(z[:, 6::12, 6::12], x['z'][h]) and
              np.array_equal(mask[h], ((instance[48, 6::12, 6::12] == actor)
                             & valid[48, 6::12, 6::12]).reshape(-1)), 'sensor or identity')
        for t, stamp in enumerate(mt.FRAMES):
            code, _ = arm_truth.visibility(past[h, t, mask[h]], x['k'][h].astype(float),
                                           z[stamp], instance[stamp], actor)
            result[h, t, mask[h]] = code
    return result


def group_stats(distance, component, supported):
    check(distance.shape == supported.shape == (len(component), 3)
          and np.isfinite(distance).all() and (distance >= 0).all(), 'position error')
    macro = [float(distance[component == i].mean()) for i in np.unique(component)]
    def avg(mask):
        return float(distance[mask].mean()) if mask.any() else None
    return dict(mm=float(distance.mean()), macro_mm=float(np.mean(macro)),
                components_mm=macro, frame_mm=distance.mean(0).tolist(),
                supported_mm=avg(supported), remainder_mm=avg(~supported))


def joint_delta(location, interval):
    check(location.shape == interval.shape and location.ndim == 1 and
          np.isfinite([location, interval]).all(), 'joint delta')
    k = 3*(np.sign(location).astype(int)+1) + np.sign(interval).astype(int)+1
    return np.bincount(k, minlength=9).reshape(3, 3).tolist()


def alarms(pred, base, pairs, owner):
    i, j, a = pairs.T
    ids, linked = owner['ids'], owner['linked']
    labels = dict(danger=owner['y'], contact=owner['contact'],
                  free=~(owner['y'] | owner['contact']))
    check(labels['danger'][i, a].all() and not labels['danger'][j, a].any()
          and np.array_equal(linked[i], linked[j]), 'pair meaning')
    rows = {}
    for family, keep in [('all', ids >= 0), ('remote', ~linked)]:
        for part, cols in [('all', np.arange(34) >= 0), ('original', np.arange(34) == 0)]:
            use = keep[:, None] & cols
            region = keep[i] & cols[a]
            pre, post = base[i, a] & ~base[j, a], pred[i, a] & ~pred[j, a]
            rows[family+'_'+part] = dict(
                gained=sc.cs.ev.counts(use & pred & ~base, labels),
                lost=sc.cs.ev.counts(use & ~pred & base, labels),
                pairs=int(region.sum()), both=int((region & post).sum()),
                fixed_pairs=int((region & post & ~pre).sum()),
                broken_pairs=int((region & ~post & pre).sum()))
    h, a = np.nonzero(pred != base)
    return dict(result=rows, changes=np.column_stack([ids[h], a, pred[h, a],
                labels['danger'][h, a], labels['contact'][h, a]]).tolist())


def audit(root, x, obj, loc, owner, train, score, swaps):
    mask, past = obj['mask'], obj['past']
    h, j = np.nonzero(mask)
    check(len(h) == 4065 and np.array_equal(mask, loc['masks_active'])
          and np.array_equal(loc['fold'], train['fold'][:39])
          and np.array_equal(loc['component'], owner['component'][:39]), 'F3 panel')
    for parent in (train, score, swaps):
        check(np.array_equal(owner['ids'], parent['ids']), 'history order')
    point = sc.al.c.ray.estimate(dict(x, valid=x['z'] > 0)).point[h, j]
    offset = past[h, :, j]-point[:, None]
    visible = exposure(root, x, mask, past)[h, :, j]
    check((visible >= 0).all(), 'support codes')
    lo, hi = loc['lower_m'][h, :, j], loc['upper_m'][h, :, j]
    part = loc['component'][h]
    results, data = {}, dict(hist=h, site=j, component=part, visibility=visible)
    for name in sc.MODES:
        dist = np.linalg.norm(train[name][h, :, j].astype(float)-offset, axis=-1)*1000.
        gap = score[name+'_gap'][h, :, j]
        err = np.maximum(0., np.maximum(lo-gap, gap-hi)).mean(1)*1000.
        data[name+'_dist'], data[name+'_error'] = dist, err
        results[name] = group_stats(dist, part, visible == 5)
    for name in sc.MODES:
        ref = name.split('_')[0]+'_correspond'
        results[name]['interval_mm'] = float(data[name+'_error'].mean())
        results[name]['delta'] = joint_delta(
            (data[name+'_dist']-data[ref+'_dist']).mean(1),
            data[name+'_error']-data[ref+'_error'])
        results[name]['alarms'] = alarms(score['own_'+name], score['own_'+ref],
                                         swaps['pairs'], owner)
    return data, results


def main(out, fit, score, data, clock, site, owner, swaps, root):
    fk, sk = pinned(out, fit), pinned(out, score)
    meta = json.loads((score/'done.json').read_bytes())
    check(meta['training'] == fk and meta['script'] == digest(Path(sc.__file__))
          and meta['site'] == sc.al.c.SITE and meta['swaps'] == sc.SWAPS, 'score identity')
    for d, k, n in [(clock, sc.al.CLOCK, 'material.npz'), (site, sc.al.c.SITE, 'sites.npz')]:
        check(pinned(out, d) == k and digest(d/n) ==
              json.loads((d/'done.json').read_bytes())['files'][n], 'label identity')
    ids, raw = sc.al.c.ir.public_inputs(data)
    check(np.array_equal(ids[:39], np.arange(39)), 'F3 prefix')
    x = {k: v[:39] for k, v in raw.items()}
    with load(out, fit, fk) as tr, load(out, score, sk) as s, load(out, owner, OWNER) as o, \
            load(out, swaps, sc.SWAPS) as w, np.load(clock/'material.npz') as obj, \
            np.load(site/'sites.npz') as loc:
        check(np.array_equal(ids, o['ids']), 'roster')
        arrays, result = audit(root, x, obj, loc, o, tr, s, w)
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha}, script=digest(Path(__file__)), fit=fk, score=sk,
         owner=OWNER, site=sc.al.c.SITE, clock=sc.al.CLOCK, swaps=sc.SWAPS, root=mt.MANIFEST,
         layers=np.bincount(arrays['visibility'].ravel(), minlength=7).tolist(),
         results=result, scope='Scoring only. Rows: position error, cols: interval error, '
         'each in decrease, equal, increase order. Changes: id, action, alarm, danger, contact. '
         'Visibility 5 is a support proxy under dense scoring, not an inference feature.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
