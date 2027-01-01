"""M51. OUT DATA BANK FIT M46 OWNER MODEL SWAPS SITE.
Separate post-hoc decision replay from labelled source interventions.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch

from . import group_fit as gf, group_model as gm, combined_score as base
from .address_effect import PIN
from .contrast_grid import equal_alt
from .leverage import check, digest, load, pinned, seal, OWNER
from .signature_targets import save

FIT = 'a7f6d93b0586ae7ec7f263e39f7a1f6c2d0c7fb3639257afc0e1c7b5241e1609'
SEED = 6851
N = 256


def supplement(before, after, proposed):
    check(before.shape == after.shape == proposed.shape and (after <= before).all(),
          'review must only withdraw')
    return after | (proposed & ~before)


def deployment(z, reviewed):
    output = {k: z[k] for k in ('ids', 'fold', 'action', 'valid')}
    check(all(np.array_equal(v, reviewed[k]) for k, v in output.items()), 'panel identity')
    for arm in gf.ARMS:
        pre, post = [reviewed[arm+'_mirror_'+s] for s in ('pre', 'post')]
        check(np.array_equal(pre, z[arm+'_native']) and
              np.array_equal(z[arm+'_native_risk'], reviewed[arm+'_mirror_pre_risk']),
              'M35 identity')
        output[arm+'_post'] = post
        for mode in gf.modes(arm):
            key = arm+'_'+mode
            proposed = z[key]
            output[key+'_alone'] = proposed
            output[key+'_union'] = proposed | post
            output[key+'_scope'] = supplement(pre, post, proposed)
    return output


def summary(pred, base_alarm, label, keep, pairs, alt):
    danger, contact = label
    free = ~(danger | contact)
    out = {}
    for col, include in [('all', np.ones(34, bool)), ('original', np.arange(34) == 0),
                         ('extra', np.arange(34) != 0)]:
        sel = include & keep[:, None]

        def counts(mask):
            return [int((sel & mask & role).sum()) for role in (danger, free, contact)]

        out[col] = dict(total=counts(sel), alerts=counts(pred), added=counts(pred & ~base_alarm),
                        lost=counts(~pred & base_alarm))
    for kind, keys in [('history', pairs), ('movement', alt)]:
        h, j, a, b = keys.T
        check(np.array_equal(keep[h], keep[j]) and danger[h, a].all() and
              not danger[j, b].any(), 'pair orientation')
        u = pred[h, a] & ~pred[j, b]
        v = base_alarm[h, a] & ~base_alarm[j, b]
        out[kind] = [int((keep[h] & field).sum()) for field in
                     (keep[h], u, u & ~v, v & ~u)]
    return out


def decisions(out, owner, m, sw):
    ids, action = out['ids'], out['action']
    check(all(np.array_equal(ids, item['ids']) for item in (owner, m, sw)), 'roster')
    danger, contact = owner['y'], owner['contact']
    i, j, a = sw['pairs'].T
    check(len(i) == 349 and np.array_equal(action[i, a], action[j, a]), 'history')
    pairs = np.column_stack((i, j, a, a))
    alt = []
    for h, row in enumerate(action):
        for a, b in equal_alt(row):
            if danger[h, a] != danger[h, b]:
                alt.append((h, h, a, b) if danger[h, a] else (h, h, b, a))
    alt = np.array(alt)
    results = {}
    for arm in gf.ARMS:
        out[arm+'_m23'] = m[arm].astype(bool)
        ref = out[arm+'_post']
        for name, pred in out.items():
            if not name.startswith(arm+'_'):
                continue
            rows = {}
            for pop, keep in [('all', ids >= 0), ('remote', ~owner['linked']), ('f3', ids < 39)]:
                rows[pop] = summary(pred, ref, (danger, contact), keep, pairs, alt)
            h, a = np.where(pred != ref)
            rows['changed'] = np.column_stack((ids[h], a, pred[h, a], danger[h, a],
                                               contact[h, a], owner['component'][h])).tolist()
            results[name] = rows
    out.update(pairs=pairs, alternatives=alt, danger=danger, contact=contact,
               linked=owner['linked'], component=owner['component'])
    return results


def rows(xyz, payload, use):
    prior, depth, d, concentration, appearance, wrong, bits = payload
    vectors, picks = [], []
    for loc, edges in gm.groups(bits & use, xyz):
        vectors.append(gm.features(loc, edges, xyz, prior, depth, d, concentration, appearance, wrong))
        picks.append(loc[np.argmax(prior[loc])])
    return np.asarray(vectors).reshape(-1, 38), np.asarray(picks, int)


def score(x, pick, theta, mode):
    if not len(x):
        return 0., -1
    prob = expit(gm.select(x, mode) @ theta[1:]+theta[0])
    i = prob.argmax()
    return prob[i], pick[i]


def exchange(left, right, mask):
    axes = (0, 0, 1, 1, 1, 1, 0)
    result = []
    for u, v, axis in zip(left, right, axes, strict=True):
        index = [slice(None)]*u.ndim
        index[axis] = mask
        value = u.copy()
        value[tuple(index)] = v[tuple(index)]
        result.append(value)
    return result


def trials(xyz, payload, keep, gen, cert):
    """Keep the same count as the physical edit, uniformly without replacement."""
    loc = np.flatnonzero(payload[-1])
    size = int(keep[loc].sum())
    for _ in range(N):
        selected = np.zeros_like(keep)
        selected[gen.choice(loc, size=size, replace=False)] = True
        x, picks = rows(xyz, payload, selected)
        sizes = np.rint(np.expm1(x[:, 1])).astype(int)
        yield x, picks, [size, (cert & selected).sum(), len(sizes), sizes.max(initial=0)]


def diagnose(bank, z, loc, arrays, v, arm):
    fold = arrays['fold'][:39]
    index = bank['index']
    select = (index[:, 0] < 39) & (arrays['fold'][index[:, 0]] == index[:, 1])
    check(np.array_equal(index[select, 0], np.arange(39)), 'held rows')
    prior = bank['source'][select].mean(1)
    delta, conc, look = (bank[arm+'_'+s][select] for s in ('offset', 'concentration', 'appearance'))
    wrong = bank['shifted_appearance'][select]
    gap = gf.sc.sweep(v.point, v.plane, v.action, delta)
    bits = (gap < -.001) & arrays['valid'][:39, None]
    fixed, face = z['fixed'][:39], z[arm+'_face'][:39]
    mask, hi = loc['masks_active'], loc['upper_m']
    no = np.zeros(mask.shape[1], bool)
    cert = hi < -.001
    active = loc['code'] == 2
    check(cert.any(-1).sum() == 90 and active.sum() == 54, 'physical roster')
    pair = arrays['pairs']
    pair = pair[(pair[:, :2] < 39).all(1)]
    i, j, a, _ = pair.T
    check(len(i) == 90 and np.array_equal(mask[i], mask[j]) and np.array_equal(fold[i], fold[j])
          and np.array_equal(v.point[i], v.point[j]), 'same decision view')

    def bundle(h, action):
        return prior[h], -gap[h, action], delta[h], conc[h], look[h], wrong[h], bits[h, action]

    def evaluate(state, h, action, keep):
        return rows(v.point[h], state, keep)

    arms = gf.modes(arm)
    params = {mode: z[arm+'_'+mode+'_theta'] for mode in arms}
    edits = ['unchanged', 'only', 'remove', 'other_active_removed', 'background_removed']
    all_edits = np.empty((len(arms), len(edits), 39, 34, 2))
    for h, a in np.ndindex(39, 34):
        state, positive = bundle(h, a), cert[h, a]
        for e, use in enumerate((~no, positive, ~positive, ~mask[h] | positive, mask[h])):
            x, picks = evaluate(state, h, a, use)
            for t, mode in enumerate(arms):
                all_edits[t, e, h, a] = score(x, picks, params[mode][fold[h]], mode)
    original = all_edits[:, 0, :, :, 0]
    for t, mode in enumerate(arms):
        key = arm+'_'+mode
        recomputed = fixed+(1.-fixed)*original[t]
        check(np.max(np.abs(recomputed-z[key+'_risk'][:39])) < 1.e-10 and
              np.array_equal((recomputed >= .5) | face, z[key][:39]) and
              np.array_equal(all_edits[t, 0, :, :, 1], z[key+'_pick'][:39]), 'replay '+key)
    # Keep the recipient fixed and independent branches unchanged.
    swapped = np.empty((len(arms), 3, len(pair), 2))
    for q, (i, j, a, _) in enumerate(pair):
        for side, (h, alt) in enumerate(((i, j), (j, i))):
            for r, which in enumerate((mask[h], ~mask[h], ~no)):
                state = exchange(bundle(h, a), bundle(alt, a), which)
                x, picks = evaluate(state, h, a, ~no)
                for t, mode in enumerate(arms):
                    p, _ = score(x, picks, params[mode][fold[h]], mode)
                    swapped[t, r, q, side] = p
                    if r == 2:
                        check(abs(p-original[t, alt, a]) < 1.e-10, 'complete exchange')
    rng = np.random.default_rng(SEED)
    audit = np.empty((2, 2, N, 4), int)
    random = np.empty((len(arms), 2, 2, N))
    for o, a in enumerate((0, 22)):
        for e, keep in enumerate((cert[10, a], ~cert[10, a])):
            for r, (x, picks, stat) in enumerate(trials(v.point[10], bundle(10, a), keep, rng, cert[10, a])):
                audit[o, e, r] = stat
                for t, mode in enumerate(arms):
                    random[t, o, e, r] = score(x, picks, params[mode][fold[10]], mode)[0]
    arrays[arm+'_edits'], arrays[arm+'_swaps'], arrays[arm+'_random'] = all_edits, swapped, random
    arrays[arm+'_audit'] = audit
    return reports(arm, arms, audit, all_edits, swapped, random, fixed, face, pair, active, cert, edits)

def reports(arm, arms, audit, edits, swapped, random, fixed, face, pair, active, cert, names):
    result = {}
    i, j, a, _ = pair.T
    hh = np.column_stack((i, j))
    aa = np.column_stack((a, a))
    lock = (fixed >= .5) | face
    for t, mode in enumerate(arms):
        risk = fixed+(1.-fixed)*edits[t, ..., 0]
        alarm = (risk >= .5) | face
        orig, only, remove = alarm[:3]
        dep = orig & only & ~remove & cert.any(-1)
        stable = orig[i, a] & ~orig[j, a]
        unlocked = stable & ~lock[i, a]
        data = dict(positive_actions=int(cert.any(-1).sum()), double=int(dep.sum()),
                    active_double=int((active & dep).sum()), both=int(stable.sum()),
                    both_unlocked=int(unlocked.sum()), examples={}, swaps={}, changes={})
        for tag, flags in zip(names[1:], alarm[1:]):
            data['changes'][tag] = [int((orig & ~flags).sum()), int((~orig & flags).sum())]
        for r, tag in enumerate(('active', 'background', 'all')):
            p = fixed[hh, aa]
            flags = (p+(1.-p)*swapped[t, r] >= .5) | face[hh, aa]
            lost, added = ~flags[:, 0], flags[:, 1]
            data['swaps'][tag] = dict(
                lost=int((orig[i, a] & lost).sum()), added=int((~orig[j, a] & added).sum()),
                lost_given_both=int((stable & lost).sum()), added_given_both=int((stable & added).sum()),
                reversed=int((stable & lost & added).sum()),
                reversed_rows=np.flatnonzero(stable & lost & added).tolist())
        for o, act in enumerate((0, 22)):
            f = fixed[10, act]
            rnd = (f+(1-f)*random[t, o] >= .5) | face[10, act]
            data['examples'][str(act)] = dict(
                risk=risk[:, 10, act].tolist(), pick=edits[t, :, 10, act, 1].astype(int).tolist(),
                double=bool(dep[10, act]), random_alerts=rnd.sum(1).tolist(),
                random_min=audit[o].min(1).tolist(), random_mean=audit[o].mean(1).tolist(),
                random_max=audit[o].max(1).tolist())
        result[arm+'_'+mode] = data
    return result


def main(out, data, bank, fit, review, owner, model, swaps, site):
    torch.set_num_threads(3)
    ids, public = gf.sc.al.c.ir.public_inputs(data)
    x = {k: value[:39] for k, value in public.items()}
    v = gf.sc.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    with load(out, fit, FIT) as z, load(out, review, PIN) as reviewed:
        arrays = deployment(z, reviewed)
    check(np.array_equal(arrays['ids'], ids) and np.array_equal(ids[:39], np.arange(39))
          and np.array_equal(arrays['action'][:39], v.action), 'action alignment')
    for key in ('rgb', 'z', 'pose'):
        check(np.array_equal(x[key][:, 48], x[key][::3, 48].repeat(3, 0)), 'matched '+key)
    files = {'predictions.npz': save(out, 'predictions.npz', **arrays)}
    with load(out, owner, OWNER) as o, load(out, model, base.MODEL) as m, load(out, swaps, gf.sc.SWAPS) as sw:
        panels = decisions(arrays, o, m, sw)
    check(pinned(out, site) == gf.sc.al.c.SITE and digest(site/'sites.npz') ==
          json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'site')
    attribution = {}
    with load(out, fit, FIT) as z, load(out, bank, gf.BANK) as payload, np.load(site/'sites.npz') as s:
        check(np.array_equal(s['code'] > 0, arrays['danger'][:39])
              and np.array_equal(s['fold'], arrays['fold'][:39]), 'site alignment')
        for arm in gf.ARMS:
            attribution.update(diagnose(payload, z, s, arrays, v, arm))
            print('complete', arm, flush=True)
    files['cases.npz'] = save(out, 'cases.npz', **arrays)
    seal(out, files=files, script=digest(Path(__file__)), bank=gf.BANK, fit=FIT, review=PIN,
         owner=OWNER, model=base.MODEL, swaps=gf.sc.SWAPS, site=gf.sc.al.c.SITE, seed=SEED,
         repeats=N, panels=panels, attribution=attribution, scope='Post-hoc development. Each arm '
         'compared to its own M46 post. Counts danger, free, contact. Pair counts eligible, both, '
         'gained, lost. Changes history id, slot, new alarm, danger, contact, component. Edits '
         'original, only certified, remove certified, remove other active, remove background. '
         'Random keeps sizes of only and removal, audit count, certified, groups, largest.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
