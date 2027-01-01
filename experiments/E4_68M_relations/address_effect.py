"""M47. OUT DATA COMBINED M35 TRANSFER DENSITY OWNER. Label-free enumeration first."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch

from . import combined_turn as ct, turn_review as tr
from .leverage import check, load, digest, seal, OWNER, SEEDS
from .signature_targets import save

PIN = '8f8b6601dc0af6a0fde98c9d9e7e76ed04c6e356ce5cf664aeb21b1889de8fa7'
ROOT = 'hy_mirror_'
ROUTES = ('post', 'geo', 'wrong')


def alternatives(hits, motion, view, public, h, i, rows, prior):
    """Reconstruct M46 support for every endpoint pair in the enlarged 2x2 x 2x2 bank."""
    _, a, j, tick = rows.T
    check((tick == 2).all() and hits[a, j].all(), 'last interval only')
    loc, r = np.unique(j, return_inverse=True)
    xyz = view.point[i, loc].astype(float)
    past = np.concatenate([xyz[None], xyz[None]+motion[::-1, loc].astype(float)])
    action = view.action[i]
    depth, k = public['z'][h].astype(float), public['k'][h].astype(float)
    basis = ct.ch.sh.motion_basis(action)
    frame = np.column_stack((basis, np.cross(basis[:, 0], basis[:, 1])))
    commands = action @ basis
    future = np.concatenate([xyz[None], xyz[None]-motion[::-1, loc].astype(float)])
    parts = np.stack([tr._penetrates(future[t], future[t+1], t, frame, commands) & hits[:, loc]
                      for t in range(3)])
    flags = ct.ch.sh.tests(past, depth, k, parts, prior[loc])['joint']
    check((parts[2, a, r] & flags[2, r]).all(), 'unverified conflict')
    retained = ct.ch.sh.retain(hits[:, loc], parts, flags)[a, r]
    lo, left = ct.ch.alt.neighborhood(past[2], k, depth[36])
    ro, right = ct.ch.alt.neighborhood(past[3], k, depth[24])
    check((lo & ro).all(), 'endpoint pairs')
    p = np.repeat(left, 4, axis=1).reshape(-1, 3)
    q = np.tile(right, (1, 4, 1)).reshape(-1, 3)
    mid = .5*(p+q)
    near, unknown = ct.ch.alt.check_middle(mid, k, depth[30])
    check(not (near & unknown).any(), 'inconsistent middle')
    anchor = np.repeat(xyz, 16, axis=0)
    penetrate = tr._penetrates(anchor-(p-anchor), anchor-(q-anchor), 2, frame, commands)
    cross = penetrate.reshape(len(action), len(loc), 16)[a, r]
    evidence = (near.astype(int)+2*unknown).reshape(-1, 16)[r]
    accepted = cross & (evidence > 0)
    jump = np.linalg.norm(left-past[2, :, None], axis=-1)
    origin = np.stack([loc % 52, loc // 52], axis=-1)
    def inside(ps):
        uv = ps @ k.T
        grid = np.rint((uv[..., :2]/uv[..., 2:] - 6.)/12.)
        return np.abs(grid-origin[:, None]).max(-1) <= 7
    window = (inside(left)[:, :, None] & inside(right)[:, None, :]).reshape(-1, 16)
    return cross, evidence, accepted, retained[:, None] | accepted, retained, jump[r], window[r]


def possible(base, sites, weights, responses, decide):
    """All alarm vectors from choosing one code per site across all actions and seeds.

    base [seeds, actions] contains immutable maxima, responses [rows,codes].
    sites is [rows,2] (action column and site). States are exact peak vectors.
    """
    states = base[None]
    for s in np.unique(sites[:, 1]):
        keep = sites[:, 1] == s
        columns = sites[keep, 0]
        values = np.unique(responses[keep].T, axis=0)
        check(len(columns) == len(np.unique(columns)), 'duplicate site')
        changes = values[:, None, :] * weights[None, :, s, None]
        check(states.size*len(values) <= 12_000_000, 'exact enumeration budget')
        updated = np.repeat(states, len(values), axis=0)
        updated[:, :, columns] = np.maximum(updated[:, :, columns],
                                             np.tile(changes, (len(states), 1, 1)))
        states = np.unique(updated, axis=0)
    return np.unique(decide(states), axis=0)


def shared(bits, key, table, ctx, lo, hi, ids, arms):
    patterns = {}
    fixed = bits.copy()
    fixed[key] = False
    h, a, s = key
    for i in np.flatnonzero((lo != hi).any(1)):
        cols = np.flatnonzero(lo[i] != hi[i])
        select = (h == i) & np.isin(a, cols)
        sites = np.column_stack((np.searchsorted(cols, a[select]), s[select]))
        source = ctx['source'][:, i]
        base = (source[:, None]*fixed[i, cols]).max(-1)
        w, b = np.array([[x[i], y[i]] for x, y in ctx['law']]).T
        def decide(states):
            z = expit(states.astype(float)*w[None, :, None]+b[None, :, None]).astype(np.float32)
            f = ctx['fixed'][i, cols]
            return ((f+(1.-f)*z.astype(float)).mean(1) >= .5) | ctx['face'][i, cols]
        paths = possible(base, sites, source, table[select], decide)
        check(paths.any(0).all() and (~paths).any(0).all(), 'extremes not attained')
        for pred in arms:
            check((paths == pred[i, cols]).all(1).any(), 'choice missing')
        patterns[int(ids[i])] = dict(columns=cols.tolist(), states=paths.astype(int).tolist())
    return patterns


def table_for(ids, key, hit, motion, rows, view, public, source):
    h, a, s = key
    check(len(np.unique(rows[:, :3], axis=0)) == len(rows) == 599 and
          len(np.unique(rows[:, [0, 2]], axis=0)) == 195, 'M46 panel')
    all_values = []
    for i in np.unique(h):
        loc = np.flatnonzero(h == i)
        all_values.append((loc, alternatives(hit[i], motion[i], view, public, ids[i],
                                             i, rows[loc], source[0, i])))
    order = np.argsort(np.concatenate([k for k, x in all_values]))
    return [np.concatenate(v)[order] for v in zip(*(x for k, x in all_values), strict=True)]


def codebook(z, rows):
    codes = {}
    for method in ROUTES:
        full = z[ROOT+method+'_rows']
        c = full[:, 4]
        check(np.array_equal(full[:, :4], rows) and ((0 <= c) & (c < 16)).all(), 'address')
        check(len(np.unique(full[:, [0, 2, 4]], axis=0)) == 195, 'shared address')
        codes[method] = c
    return codes

def infer(out, data, z, old, ref, density):
    ids, public = ct.al.c.ir.public_inputs(data)
    x = {k: v[ids] for k, v in public.items()}
    view = ct.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    check(np.array_equal(z['ids'], ids) and np.array_equal(ids, old['ids']) and
          np.array_equal(z['fold'], ref['fold'][ids]) and np.array_equal(z['fold'], old['fold'])
          and np.array_equal(z['action'], view.action), 'inference panel')
    ctx = ct.sc.sw.context(out, ref, density, z)
    source, valid = ctx['source'], z['valid']
    check(all((w >= 0).all() for w, b in ctx['law']) and (source >= 0).all()
          and ((0 <= ctx['fixed']) & (ctx['fixed'] <= 1)).all(), 'monotone model')
    motion = old['hy_joint'].astype(float)
    hit = (ct.sc.sweep(view.point, view.plane, view.action, motion) < -.001) & valid[:, None]
    rows = z[ROOT+'post_rows'][:, :4]
    codes = codebook(z, rows)
    h, a, j, _ = rows.T
    index = np.searchsorted(ids, h)
    check(np.array_equal(ids[index], h), 'row history')
    key = index, a, j
    cross, mid, accepted, table, retained, jump, window = table_for(
        ids, key, hit, motion, rows, view, public, source)
    seq = np.arange(len(rows))
    hu = np.unique(rows[:, [0, 2]], return_index=True, axis=0)[1]
    fields = dict(ids=ids, fold=z['fold'], rows=rows, cross=cross, middle=mid, retained=retained,
                  support=table, jump=jump, window=window, original=np.packbits(hit, axis=-1))
    options = dict(pre=np.ones(len(rows), bool), minimum=table.all(1), maximum=table.any(1))
    summary = {}
    for method, code in codes.items():
        check(window[seq, code].all(), 'outside neighborhood')
        options[method] = table[seq, code]
        fields[method+'_codes'] = code
        change = codes['post'] != code
        altered = accepted[seq, codes['post']] != accepted[seq, code]
        dif = options['post'] != options[method]
        gap = jump[hu, code[hu]//4]*1000.
        summary[method] = dict(rows=int(change.sum()), sites=int(change[hu].sum()),
                               different_penetration=int((cross[seq, codes['post']] != cross[seq, code]).sum()),
                               different_middle=int((mid[seq, codes['post']] != mid[seq, code]).sum()),
                               different_joint=int(altered.sum()), support=int(dif.sum()),
                               support_actions=len(np.unique(rows[dif, :2], axis=0)),
                               jump_mm=np.quantile(gap, [0, .5, .9, 1]).tolist())
    for name, mask in options.items():
        bits = hit.copy()
        bits[key] = mask
        risk, alarm = ct.sc.cs.estimate([bits]*len(SEEDS), source, ctx['law'], ctx['fixed'], ctx['face'])
        pick = ct.sc.cs.nomination(bits, source.mean(0))
        peak = np.stack([(v[:, None]*bits).max(-1) for v in source])
        if name in (*ROUTES, 'pre'):
            check(all(np.array_equal(z[ROOT+name+suffix], field) for suffix, field in
                      [('_risk', risk), ('', alarm), ('_pick', pick)]), 'replay '+name)
        fields.update({name: alarm, name+'_risk': risk, name+'_pick': pick, name+'_peak': peak})
    for name in ROUTES:
        count = lambda tag: int((fields[name+tag] != fields['post'+tag]).sum())
        summary[name].update(peaks=int((fields[name+'_peak'] != fields['post_peak']).any(0).sum()),
                             risk=count('_risk'), picks=count('_pick'), alarms=count(''))
        check((fields['minimum'] <= fields[name]).all() and (fields[name] <= fields['maximum']).all()
              and (fields['maximum'] <= fields['pre']).all(), 'bounds')
    patterns = shared(hit, key, table, ctx, fields['minimum'], fields['maximum'], ids,
                      [fields[m] for m in ROUTES])
    info = dict(sites=len(hu), rows=len(rows), choices=summary, variable_rows=int(
        (table.all(1) != table.any(1)).sum()), variable_scores=int(
        (fields['minimum_risk'] != fields['maximum_risk']).sum()),
        outside=int((~window[hu]).sum()), patterns=patterns)
    return fields, info


def score(fields, patterns, owner):
    ids = fields['ids']
    check(np.array_equal(ids, owner['ids']) and np.array_equal(owner['fold'], fields['fold']),
          'outcome order')
    y, contact = owner['y'], owner['contact']
    low, high, baseline = (fields[k] for k in ('minimum', 'maximum', 'post'))
    i, a = np.where(low != high)
    changes = np.column_stack([ids[i], a, owner['component'][i], y[i, a], contact[i, a],
                               baseline[i, a], fields['minimum_risk'][i, a],
                               fields['maximum_risk'][i, a]]).tolist()
    total, shared_wins = 0, 0
    for h, group in patterns.items():
        ix = int(np.searchsorted(ids, h))
        columns = group['columns']
        value = np.array(group['states'], dtype=bool)
        correct = y[ix, columns]
        base_ok = baseline[ix, columns] == correct
        ok = value == correct[None]
        no_loss = ok[:, base_ok].all(1)
        check(no_loss.any(), 'native pattern not recovered')
        group['prior_errors'] = int((~base_ok).sum())
        group['max_fixes_no_loss'] = int(ok[no_loss].sum(1).max()-base_ok.sum())
        total += group['prior_errors']
        shared_wins += group['max_fixes_no_loss']
    check(total == int((baseline[i, a] != y[i, a]).sum()), 'possible corrections')
    return dict(variable=changes, individual=total, shared_no_loss=shared_wins)


def main(out, data, combined, oldfit, reference, density, owner):
    torch.set_num_threads(3)
    with (load(out, combined, PIN) as z, load(out, oldfit, ct.ac.OLDFIT) as old,
          load(out, reference, ct.PINS['fit']) as ref):
        fields, info = infer(out, data, z, old, ref, density)
    sha = save(out, 'cases.npz', **fields)
    with load(out, owner, OWNER) as o:
        result = score(fields, info['patterns'], o)
    seal(out, files={'cases.npz': sha}, script=digest(Path(__file__)), combined=PIN,
         oldfit=ct.ac.OLDFIT, transfer=ct.PINS['fit'], density=ct.al.transfer.PINS['density'],
         owner=OWNER, **info, **result, scope='M46 HY mirror disputed endpoint sensitivity. '
         '16 enlarged geometric options per history-site. No material identity guarantee. '
         'Rows history/action/group/danger/contact/post/low risk/high risk. '
         'Jump at 0.5s in mm min, median, p90, max over unique sites.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
