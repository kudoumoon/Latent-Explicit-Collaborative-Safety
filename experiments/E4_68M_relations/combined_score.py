"""M46 offline development scoring. OUT FIT OWNER MODEL SWAPS SITE."""
import json
from pathlib import Path
import sys

import numpy as np

from . import aligned_score as sc, consequence_score as cs
from .action_contrast_score import paired
from .leverage import check, digest, load, pinned, seal, OWNER
from .signature_targets import save
from .turn_score import subgroup

ARMS = ('geometry', 'hy', 'shifted')
MODES = ('mirror', 'learned', 'rankone')
MODEL = sc.al.c.ir.PINS['model']


def stages(arm):
    return ('pre', 'post', 'low', 'ties') + (('geo', 'wrong') if arm == 'hy' else ())


def comparisons():
    for arm in ARMS:
        for mode in MODES:
            stem = f'{arm}_{mode}_'
            post = stem+'post'
            yield post, stem+'pre'
            yield post, 'm23_'+arm
            if mode != 'mirror':
                yield post, arm+'_mirror_post'
                yield stem+'pre', arm+'_mirror_pre'
            for stage in stages(arm)[2:]:
                yield stem+stage, post


def predictions(z, names):
    expected = {f'{a}_{m}_{s}' for a in ARMS for m in MODES for s in stages(a)}
    check(len(names) == len(expected) and set(names) == expected, 'method roster')
    arrays = {k: z[k] for k in ('ids', 'fold', 'action', 'valid')}
    valid = arrays['valid']
    check(valid.shape == (162, 1560) and valid.dtype == bool
          and np.array_equal(arrays['ids'][:39], np.arange(39))
          and arrays['action'].shape == (162, 34, 3)
          and np.isfinite(arrays['action']).all(), 'prediction panel')
    for name in names:
        alarm, risk, pick = [z[name+s] for s in ('', '_risk', '_pick')]
        check(alarm.shape == risk.shape == pick.shape == (162, 34) and alarm.dtype == bool
              and risk.dtype.kind == 'f' and ((0 <= risk) & (risk <= 1)).all()
              and not ((risk >= .5) & ~alarm).any() and pick.dtype.kind == 'i'
              and ((pick >= -1) & (pick < valid.shape[1])).all()
              and (np.take_along_axis(valid, pick, axis=1) | (pick == -1)).all(), name)
        arrays[name], arrays[name+'_risk'], arrays[name+'_pick'] = alarm, risk, pick
    for name in names:
        stem, stage = name.rsplit('_', 1)
        ceiling = stem+('_post' if stage == 'low' else '_pre')
        check((arrays[name] <= arrays[ceiling]).all()
              and (arrays[name+'_risk'] <= arrays[ceiling+'_risk']).all(), 'review bound '+name)
    return arrays


def contrasts(arrays, owner, swaps):
    pairs, ids, comp = swaps['pairs'], arrays['ids'], owner['component']
    i, j, a = pairs.T
    check(np.array_equal(swaps['ids'], ids) and pairs.shape == (349, 3)
          and np.array_equal(comp[i], comp[j]) and (a == 0).sum() == 86
          and (~owner['linked'][i]).sum() == 180
          and np.array_equal(arrays['action'][i, a], arrays['action'][j, a]), 'swap alignment')
    y, contact = owner['y'], owner['contact']
    labels = dict(danger=y, contact=contact, free=~(y | contact))
    arrays.update(pairs=pairs, component=comp, linked=owner['linked'], y=y, contact=contact)
    results = {}
    for name, ref in comparisons():
        pred, base = arrays[name], arrays[ref]
        row = paired(pred, arrays[name+'_risk'], base, pairs, owner)
        for pop, keep in dict(without8=comp != 8, f3=ids < 39, other=ids >= 39).items():
            for part, counts in subgroup(pred, base, pairs, labels, keep).items():
                row['result'][pop+'_'+part] = counts
        for entry in row['result'].values():
            gained, lost = entry['gained'], entry['lost']
            entry['new_errors'] = dict(danger=lost['danger'], free=gained['free'],
                                       contact=gained['contact'])
        results[name+'__'+ref] = row
    return results


def overlap(arrays, arm):
    """Keep opposite-signed changes separate, even at the same action address."""
    y = arrays['y']
    rows = {}
    for name, right in [('fixed', True), ('broken', False)]:
        pre, post = [(arrays[f'{arm}_learned_{s}'] != arrays[f'{arm}_mirror_{s}'])
                     & ((arrays[f'{arm}_learned_{s}'] == y) == right) for s in ('pre', 'post')]
        rows[name] = {}
        for region, mask in [('both', pre & post), ('pre_only', pre & ~post),
                             ('post_only', post & ~pre)]:
            h, a = np.where(mask)
            rows[name][region] = np.column_stack((arrays['ids'][h], a, y[h, a],
                                                  arrays['contact'][h, a],
                                                  arrays['component'][h])).tolist()
    return rows


def locations(arrays, site, names):
    mask, comp = site['masks_active'], site['component']
    check(mask.sum() == 4065 and not (mask & ~arrays['valid'][:39]).any()
          and np.array_equal(comp, arrays['component'][:39])
          and np.array_equal(site['fold'], arrays['fold'][:39])
          and np.array_equal(site['code'] > 0, arrays['y'][:39])
          and np.array_equal(site['contact'], arrays['contact'][:39]), 'F3 alignment')
    labels = cs.classify(mask[:, None], site['lower_m'], site['upper_m'])
    h, a = np.where((labels == 0).any(-1))
    check(len(h) == 90 and [(labels == j).sum() for j in range(3)] == [4702, 133137, 371],
          'site populations')
    arrays['top_rows'] = np.column_stack((h, a))
    result = {}
    for name in names:
        pick = arrays[name+'_pick'][h, a]
        kind = np.where(pick >= 0, labels[h, a, pick], 4)
        arrays[name+'_top'] = kind
        result[name] = dict(top=np.bincount(kind, minlength=5).tolist(),
                            original=np.bincount(kind[a == 0], minlength=5).tolist(),
                            by_component={str(g): np.bincount(kind[comp[h] == g], minlength=5).tolist()
                                          for g in np.unique(comp)})
    return result


def main(out, fit, owner, model, swaps, site):
    key = pinned(out, fit)
    meta = json.loads((fit/'done.json').read_bytes())
    check(meta['script'] == digest(Path(__file__).with_name('combined_turn.py'))
          and meta['review'] == digest(Path(__file__).with_name('turn_review.py'))
          and meta['model'] == MODEL, 'inference identity')
    names = meta['names']
    with load(out, fit, key) as z:
        arrays = predictions(z, names)
    check(pinned(out, site) == sc.al.c.SITE and digest(site/'sites.npz') ==
          json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'site receipt')
    with (load(out, owner, OWNER) as o, load(out, model, MODEL) as m,
          load(out, swaps, sc.SWAPS) as w, np.load(site/'sites.npz') as loc):
        for arm in ARMS:
            check(m[arm].shape == (162, 34) and np.isin(m[arm], (0, 1)).all(), 'M23 '+arm)
            arrays['m23_'+arm] = m[arm].astype(bool)
            arrays['m23_'+arm+'_risk'] = m[arm+'_risk']
        panels = cs.evaluate(arrays, o, m)
        changes = contrasts(arrays, o, w)
        local = locations(arrays, loc, names)
    intersections = {arm: overlap(arrays, arm) for arm in ARMS}
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha}, training=key, script=digest(Path(__file__)), owner=OWNER,
         swaps=sc.SWAPS, site=sc.al.c.SITE, model=MODEL, panels=panels, changes=changes,
         locations=local, overlap=intersections, components=arrays['component'].tolist(),
         scope='Development only. Panels vs M23 HY. Changes method__reference: id, action, '
               'new alarm, danger, contact. Pair changes: danger id, legal id, action, now both '
               'correct, component. Overlap learned vs mirror: id, action, danger, contact, '
               'component. Top bins penetrating, separated, ambiguous, other, absent.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
