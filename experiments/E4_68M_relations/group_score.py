"""M50. OUT FIT OWNER MODEL SWAPS SITE. Evaluate sealed group predictions."""
import json
from pathlib import Path
import sys

import numpy as np

from . import group_fit as gf, group_model as gm, combined_score as base
from .leverage import OWNER, check, digest, load, pinned, seal
from .signature_targets import save


def deltas(pred, ref, pairs, linked, component):
    i, j, a = pairs.T
    result = (pred[i, a] & ~pred[j, a]).astype(int)-(ref[i, a] & ~ref[j, a])
    per = {str(g): int(result[component[i] == g].sum()) for g in np.unique(component[~linked])}
    overall = sum(per.values())
    return dict(by_component=per, net=overall, worst_delete=overall-max(per.values()),
                stable=overall > 0 and overall > max(per.values()))


def comparisons():
    for arm in gf.ARMS:
        for mode in gf.modes(arm):
            yield arm+'_'+mode, arm+'_native'
        yield arm+'_relation', arm+'_point'
        yield arm+'_relation', arm+'_reversed'
        if arm != 'geometry':
            yield arm+'_full', arm+'_relation'
    for rhs in ['hy_peak', 'hy_count', 'hy_point', 'hy_wrong', 'shifted_full', 'geometry_relation',
                'm23_hy', 'm23_geometry']:
        yield 'hy_full', rhs


def group_types(table, sites, mask, low, high):
    support = []
    cursor = 0
    for h, _, a, _, n in table:
        loc = sites[cursor:cursor+n]
        cursor += n
        if h >= 39:
            continue
        is_active = mask[h, loc]
        positive = int((high[h, a, loc] < -.001).sum())
        uncertain = int((low[h, a, loc] < -.001).sum())-positive
        support.append([positive, uncertain, int(is_active.sum())-positive-uncertain,
                        n-int(is_active.sum())])
    check(cursor == len(sites), 'membership')
    return np.array(support, dtype=int)


def intervention(z, arm, site, arrays):
    table, held = z[arm+'_groups'], z[arm+'_held']
    h, k, a, pick, length = table.T
    check(np.array_equal(held, arrays['fold'][h] == k)
          and (z[arm+'_labels'][held] == -2).all(), 'held-out predictions')
    # Keep the exact same grouping and per-group probability during deletion.
    sites = z[arm+'_sites']
    t = table[held]
    loc = sites[np.repeat(held, length)]
    types = group_types(t, loc, site['masks_active'], site['lower_m'], site['upper_m'])
    f3 = t[:, 0] < 39
    h, _, a, pick, n = t[f3].T
    check((types >= 0).all() and np.array_equal(types.sum(1), n), 'group categories')
    pos = types[:, 0] > 0
    active = types[:, :3].sum(1) > 0
    fixed = arrays['fixed'][:39]
    face = arrays[arm+'_face'][:39]
    code = site['code']
    check((code == 2).sum() == 54, 'active only')
    results = {}
    for mode in gf.modes(arm):
        name = arm+'_'+mode
        score = z[name+'_prob'][f3]

        def read(use):
            peak, best = gm.collapse(score[use], h[use], a[use], 39)
            risk = fixed+(1.-fixed)*peak
            return risk, (risk >= .5) | face, best

        risk, alarm, best = read(h >= 0)
        check(np.array_equal(risk, arrays[name+'_risk'][:39])
              and np.array_equal(alarm, arrays[name][:39])
              and np.array_equal(np.where(best >= 0, pick[best], -1), arrays[name+'_pick'][:39]),
              'group replay '+name)
        variants = {'only_cert_group': pos, 'drop_cert_group': ~pos,
                    'drop_other_active': ~active | pos, 'drop_background': active,
                    'empty': h < 0}
        row, what = {}, {}
        for key, keep in variants.items():
            _, changed, _ = read(keep)
            check((changed <= alarm).all(), 'monotone deletion')
            what[key] = changed
            arrays[name+'_'+key] = changed
            row[key] = dict(dropped=int((alarm & ~changed).sum()),
                            active_lost=int(((code == 2) & alarm & ~changed).sum()))
        dep = alarm & what['only_cert_group'] & ~what['drop_cert_group']
        arrays[name+'_depends'] = dep
        row.update(active_alarm=int(alarm[code == 2].sum()), active_double=int(dep[code == 2].sum()),
                   all_double=int(dep.sum()), cert_winner=int(((best >= 0) & pos[best]).sum()),
                   certified_groups=int(pos.sum()), mixed_groups=int((pos & (types[:, 0] < n)).sum()))
        row['examples'] = {}
        for action in (0, 22):
            b = best[10, action]
            row['examples'][str(action)] = dict(
                risk=float(risk[10, action]), alarm=bool(alarm[10, action]),
                pick=int(arrays[name+'_pick'][10, action]),
                winner_types=types[b].tolist() if b >= 0 else None, double=bool(dep[10, action]),
                groups=[dict(score=float(score[r]), counts=types[r].tolist(), pick=int(pick[r]))
                        for r in np.flatnonzero((h == 10) & (a == action))])
        results[name] = row
    return results


def main(out, fit, owner, model, swaps, site):
    key = pinned(out, fit)
    meta = json.loads((fit/'done.json').read_bytes())
    check(meta['script'] == digest(Path(gf.__file__)) and meta['model'] == digest(Path(gm.__file__))
          and meta['bank'] == gf.BANK, 'fit identity')
    check(pinned(out, site) == gf.sc.al.c.SITE and digest(site/'sites.npz') ==
          json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'support targets')
    with (load(out, fit, key) as z, load(out, owner, OWNER) as o, load(out, model, base.MODEL) as m,
          load(out, swaps, gf.sc.SWAPS) as sw, np.load(site/'sites.npz') as s):
        names = [arm+'_'+mode for arm in gf.ARMS for mode in ['native', *gf.modes(arm)]]
        arrays = {k: z[k] for k in ('ids', 'fold', 'valid', 'action', 'fixed')}
        for name in names:
            for extra in ('', '_risk', '_pick'):
                arrays[name+extra] = z[name+extra]
        for arm in gf.ARMS:
            arrays[arm+'_face'] = z[arm+'_face']
            arrays['m23_'+arm] = m[arm].astype(bool)
            arrays['m23_'+arm+'_risk'] = m[arm+'_risk']
        arrays.update(pairs=sw['pairs'], y=o['y'], contact=o['contact'],
                      component=o['component'], linked=o['linked'])
        i, j, a = arrays['pairs'].T
        check(np.array_equal(sw['ids'], arrays['ids']) and len(i) == 349 and
              (~arrays['linked'][i]).sum() == 180 and
              np.array_equal(arrays['component'][i], arrays['component'][j]) and
              np.array_equal(arrays['action'][i, a], arrays['action'][j, a]), 'pairs')
        loc = base.locations(arrays, s, names)
        panels = base.cs.evaluate(arrays, o, m)
        changes, groups, empty = {}, {}, {}
        for arm in gf.ARMS:
            groups.update(intervention(z, arm, s, arrays))
            no = z[arm+'_no_group']
            native, fitted = arrays[arm+'_native'], arrays[arm+'_peak']
            check(all(np.array_equal(arrays[arm+'_'+mode][no], fitted[no])
                      for mode in gf.modes(arm)) and (fitted[no] <= native[no]).all(), 'empty groups')
            empty[arm] = dict(n=int(no.sum()), dropped=base.cs.ev.counts(no & native & ~fitted,
                              dict(danger=o['y'], free=~(o['contact'] | o['y']), contact=o['contact'])))
        for lhs, rhs in comparisons():
            p, b = arrays[lhs], arrays[rhs]
            c = base.paired(p, arrays[lhs+'_risk'], b, arrays['pairs'], o)
            c['remote'] = deltas(p, b, arrays['pairs'], arrays['linked'], arrays['component'])
            changes[lhs+'__'+rhs] = c
        gate = changes['hy_full__hy_native']['result']['all_all']
        safe = gate['lost']['danger'] == 0 and gate['gained']['contact'] == 0
        stable = all(changes['hy_full__hy_'+k]['remote']['stable'] for k in ('peak', 'count'))
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha}, training=key, script=digest(Path(__file__)), owner=OWNER,
         model=base.MODEL, swaps=gf.sc.SWAPS, site=gf.sc.al.c.SITE, panels=panels, changes=changes,
         locations=loc, groups=groups, empty=empty, no_new_miss_or_contact=safe, primary=stable,
         scope='Offline only. Changes [id, action, new alarm, danger, contact]. Example counts '
               'certified, uncertain, other active, background. Deletion at group level only. '
               'Physical certification here means observed active penetration at one site.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
