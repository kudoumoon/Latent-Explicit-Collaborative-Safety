"""M49. Privileged F3 interventions, not deployable.
OUT DATA M35FIT M35SCORE TRANSFER DENSITY CLOCK SITE OWNER SWAPS.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import turn_probe as tp, aligned_score as sc, action_contrast as ac
from .leverage import check, digest, load, pinned, seal, OWNER, SEEDS
from .signature_targets import save

MODES = ('native', 'mean', 'shape', 'both', 'reverse', 'flat')
TOL = .001


def fields(motion, truth, mask):
    """2x2 of observed-centre mean displacement and centred spatial residual."""
    check(motion.shape == truth.shape == (len(mask), 3, mask.shape[1], 3) and mask.any(1).all(),
          'material field')
    out = {mode: motion.copy() for mode in MODES}
    for i, active in enumerate(mask):
        pred, real = motion[i][:, active], truth[i][:, active]
        mu, target = pred.mean(1, keepdims=True), real.mean(1, keepdims=True)
        out['mean'][i][:, active] = target + (pred-mu)
        out['shape'][i][:, active] = mu + (real-target)
        out['both'][i][:, active] = real
        out['reverse'][i][:, active] = real[:, ::-1]
        out['flat'][i][:, active] = target
    check(np.max(np.abs(out['mean']+out['shape']-motion-out['both'])) < 1.e-10,
          'motion factorial')
    return out


def read(bits, weights, laws, fixed, face, positive):
    risk, alarm = sc.cs.estimate([bits]*len(SEEDS), weights, laws, fixed, face)
    score = weights.mean(0)
    pick = sc.cs.nomination(bits, score)
    ranks = np.where(bits, score[:, None], -np.inf)
    first = bits & (ranks == ranks.max(-1, keepdims=True))
    eligible = positive.any(-1)
    ties = dict(multiple=int(((first.sum(-1) > 1) & eligible).sum()),
                any_right=int((positive & first).any(-1).sum()),
                all_right=int((first.any(-1) & ~(first & ~positive).any(-1)).sum()),
                chosen=int(((pick >= 0) & np.take_along_axis(positive, pick[..., None], -1)[..., 0]).sum()))
    return risk, alarm, pick, ties


def envelope(base, mask, lo, hi):
    bg = base & ~mask[:, None]
    return dict(background=bg, certified=bg | (mask[:, None] & (hi < -TOL)),
                possible=bg | (mask[:, None] & (lo < -TOL)), unlimited=bg | mask[:, None])


def limits(bounds, alarms, truth, contact, pairs):
    def categories(where):
        return {k: int((where & flag).sum()) for k, flag in
                [('fixed', truth == 1), ('active', truth == 2), ('dual', truth == 3),
                 ('free', (truth == 0) & ~contact), ('contact', contact)]}
    info = {}
    i, j, a = pairs.T
    for k, v in bounds.items():
        info[k] = dict(all=categories(v), original=categories(v & (np.arange(34) == 0)),
                       both=int((v[i, a] & ~v[j, a]).sum()))
    low, high = bounds['certified'], bounds['possible']
    check((bounds['background'] <= low).all() and (low <= high).all()
          and (high <= bounds['unlimited']).all(), 'physical envelope')
    info['maybe'] = np.column_stack(np.where(high != low)).tolist()
    info['never_seen'] = np.column_stack(np.where((truth >= 2) & ~high)).tolist()
    info['original_missed'] = np.flatnonzero((truth[:, 0] > 0) & ~high[:, 0]).tolist()
    for val in alarms:
        check((bounds['background'] <= val).all() and (val <= bounds['unlimited']).all(),
              'unrestricted envelope')
    return info


def intervention(arm, obs, model, frozen, ref, density, meta, ctx, out_arrays):
    mask, past, source, truth, contact, lo, hi, comp, rotating, pairs = obs
    face = ref[arm+'__hit'][:39].any(-1)
    valid = ref['valid_site'][:39]
    check((valid | ~mask).all(), 'support')
    laws = []
    for seed in SEEDS:
        w, b = sc.cs.sh.read_law(density, meta, f'{arm}_{seed}', ref['fold'])
        check((w[:39] > 0).all(), 'non-monotone score')
        laws.append((w[:39], b[:39]))
    weights = ctx['source']
    check(((0 <= weights) & (weights <= 1)).all(), 'prior')
    options = dict(original=weights, boosted=np.where(mask[None], 1., weights))
    positive = mask[:, None] & (hi < -TOL)
    delta = past-source.point[:, None]
    key = arm+'_joint'
    motion = model[key][:39].astype(float)
    base = frozen['own_'+key][:39]
    results = {}
    for mode, choice in fields(motion, delta, mask).items():
        gap = sc.sweep(source.point, source.plane, source.action, choice)
        check(np.isfinite(gap).all(), 'finite')
        bits = (gap < -TOL) & valid[:, None]
        if mode == 'native':
            checks = envelope(bits, mask, lo, hi)
            check(np.array_equal(gap, frozen[key+'_gap']), 'M35 physical replay')
        check(np.array_equal(bits & ~mask[:, None], checks['background']), 'fixed background')
        if mode == 'both':
            only = (bits & mask[:, None]).any(-1)
            i, j, a = pairs.T
            check((only[i, a] & ~only[j, a]).sum() == 88 and
                  (only & (truth == 0) & ~contact).sum() == 7, 'M7 mirror control')
        change = np.linalg.norm((choice-motion).transpose(0, 2, 1, 3)[mask], axis=-1)
        out_arrays[arm+'_'+mode+'_support'] = np.packbits(bits, axis=-1)
        out_arrays[arm+'_'+mode+'_point_change'] = change
        for law, values in options.items():
            name = arm+'_'+mode+'_'+law
            risk, alarm, pick, ties = read(bits, values, laws, ctx['fixed'], face, positive)
            if law == 'original':
                if mode == 'native':
                    check(np.array_equal(alarm, base) and np.array_equal(risk, frozen['own_'+key+'_risk'][:39])
                          and np.array_equal(pick, frozen[key+'_pick'][:39]), 'M35 replay')
            else:
                check((out_arrays[arm+'_'+mode+'_original'] <= alarm).all(), 'boost')
            out_arrays.update({name: alarm, name+'_risk': risk, name+'_pick': pick})
            metrics = tp.metrics(gap, bits, pick, risk, alarm, base, mask, lo, hi, truth,
                                 contact, rotating, comp, source.action, pairs, face, ctx['fixed'])
            metrics['tied_top'] = ties
            only = sc.cs.estimate([bits & positive]*len(SEEDS), values, laws, ctx['fixed'], face)[1]
            removed = sc.cs.estimate([bits & ~positive]*len(SEEDS), values, laws, ctx['fixed'], face)[1]
            test = alarm & only & ~removed
            check((test <= positive.any(-1)).all(), 'support contrast')
            metrics['depends'] = dict(n=int(test.sum()), original=int(test[:, 0].sum()),
                                      recovered=np.column_stack(np.where(test & ~base)).tolist())
            out_arrays[name+'_depends'] = test
            metrics['motion_change'] = {}
            for region, use in [('rotation', rotating), ('other', ~rotating)]:
                mm = change[use[np.nonzero(mask)[0]]]
                metrics['motion_change'][region] = [float(mm.mean()*1000.), int((mm > 1.e-6).sum()), mm.size]
            results[name] = metrics
    bounds = {}
    for law, values in options.items():
        votes = {}
        for tag, bits in checks.items():
            risk, alarm, pick, ties = read(bits, values, laws, ctx['fixed'], face, positive)
            votes[tag] = alarm
            name = arm+'_'+tag+'_'+law
            out_arrays.update({name: alarm, name+'_risk': risk})
        alarms = [out_arrays[arm+'_'+m+'_'+law] for m in MODES]
        bounds[arm+'_'+law] = limits(votes, alarms, truth, contact, pairs)
    return results, bounds


def contrasts(arrays, arm, law):
    def readout(mode, field=''):
        return arrays[arm+'_'+mode+'_'+law+field]
    diffs = {}
    for plus, minus in [('shape', 'native'), ('both', 'mean'), ('mean', 'native'),
                        ('both', 'shape'), ('both', 'flat'), ('both', 'reverse')]:
        a, b = readout(plus), readout(minus)
        i, j = np.where(a != b)
        diffs[plus+'__'+minus] = np.column_stack([i, j, a[i, j], arrays['truth'][i, j],
                                                  arrays['contact'][i, j],
                                                  arrays['component'][i]]).tolist()
    for field in ('', '_risk'):
        d = sum(s*readout(m, field).astype(float) for s, m in
                [(1, 'both'), (-1, 'mean'), (-1, 'shape'), (1, 'native')])
        arrays[arm+'_'+law+'_interaction'+field] = d
        if not field:
            i, j = np.where(d != 0)
            diffs['interaction'] = np.column_stack([i, j, d[i, j].astype(int)]).tolist()
    return diffs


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
        past = obj['past']
        tp.verify(source.point, past, affine, mask)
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
        obs = mask, past, source, truth, contact, lo, hi, comp, rotating, pairs
        bounds, changes = {}, {}
        for arm in sc.al.ARMS:
            rows, limits_by_arm = intervention(arm, obs, z, old, ref, density, meta, ctx, arrays)
            results.update(rows)
            bounds.update(limits_by_arm)
            for law in ('original', 'boosted'):
                changes[arm+'_'+law] = contrasts(arrays, arm, law)
            print('scored', arm, flush=True)
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha}, script=digest(Path(__file__)), oldfit=ac.OLDFIT,
         oldscore=ac.OLDSCORE, transfer=sc.al.c.ir.PINS['fit'], density=sc.al.transfer.PINS['density'],
         owner=OWNER, swaps=sc.SWAPS, clock=sc.al.CLOCK, site=sc.al.c.SITE, reports=results,
         bounds=bounds, changes=changes, scope='F3 privileged intervention. Counts total, alarm, '
         'gained, lost vs frozen arm. Contrast rows: history, slot, new alert, code, contact, '
         'component. Interaction = both - mean - shape + native. Boosting sets active priors '
         'to one, preserving all other contributions. Motion change in mm, count above 1 um, N.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
