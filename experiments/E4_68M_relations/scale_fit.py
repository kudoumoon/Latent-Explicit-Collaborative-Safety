"""M73b. Vary training exposure with fold-independent observation queries."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from . import event_field as field, scale_observation as obs
from .event_field import (ig, ir, eh, er, hc, bs, labels, motions, view_key,
                          region_masks, interaction, save, s)
from .leverage import check, load, pinned, digest, seal, OWNER
from .fullsensor_owners import MODEL

CACHE = 'e55a57bc586a4b8acca4e81fa00604963b25b89ca7c0a80db5a9598ef4b4403d'
ARMS = ('current', 'geometry', 'broadcast', 'plain', 'raw', 'pseudo', 'shifted', 'full')
NO_SITE = ARMS[:3]


def features(g, v, tr):
    center = g[tr].mean((0, 1))
    geo = g-center
    def rms(x):
        scale = np.sqrt(np.einsum('ijk,ijk->i', x, x)[tr].mean()/x.shape[1])
        check(np.isfinite(scale) and scale > 0., 'block RMS')
        return scale
    gscale = rms(geo)
    x = np.concatenate([np.ones((*g.shape[:2], 1)), geo/gscale], -1)
    if not v.shape[-1]:
        return x, np.r_[center, gscale]
    hscale = rms(v)
    return np.concatenate([x, v/hscale], -1), np.r_[center, gscale, hscale]


def learn(z, o, allowed, bank, fields, native, mask4, good):
    shared, mask = mask4
    h = z['swaps'][good, 0]
    designs = {}
    for view in range(3):
        designs[view], pressure = field.contrasts(native, fields, shared, mask, z['swaps'],
                                                  z['alt'], good, view)
        if view == 0:
            z['query_change'] = pressure
    z['sites'] = np.column_stack([shared.sum(1), mask.sum(2)])
    z['local'] = np.zeros((len(ARMS), 39, 34, shared.shape[-1]))
    fold = z['fold']
    n = len(fold)
    counts = []
    check(np.array_equal(np.unique(fold), np.arange(4)), 'fold range')
    for f in range(4):
        val = fold == f
        tr = allowed & ~val
        check(not np.intersect1d(z['family'][tr], z['family'][val]).size, 'exposure')
        check(np.array_equal(tr[h], tr[z['swaps'][good, 2]]) and tr[h].any(), 'paired exposure')
        z[f'train_{f}'] = tr
        counts.append([int(tr.sum()), int(z['active_block'][tr].sum()),
                       int(o['contact'][tr].sum()), int(tr[h].sum())])
        for j, name in enumerate(ARMS):
            view = view_key(name)
            g = bank['current' if name == 'current' else 'geometry']
            cut = g.shape[-1]+1
            bank_v = bank[obs.VIEWS[view]] if name not in ('geometry', 'current') else g[..., :0]
            x, norm = features(g, bank_v, tr)
            diff = None
            if name not in (*NO_SITE, 'plain'):
                diff = designs[view][tr[h], int(name != 'raw')]/norm[-1]
            coef, diag = s.fit(x[tr], z['active_block'][tr], diff)
            z[f'{name}_coef_{f}'] = coef
            z[f'{name}_norm_{f}'] = norm
            z[f'{name}_diag_{f}'] = np.array(diag)
            print(f, name, diag, flush=True)
            scores = z.setdefault(name, np.full((n, 34), np.nan))
            scores[val] = x[val]@coef
            if name == 'full':
                rolled = z.setdefault('roll', np.full((n, 34), np.nan))
                rolled[val] = x[val, :, :cut]@coef[:cut]+bank['shifted'][val]@coef[cut:]/norm[-1]
            if name in NO_SITE:
                continue
            w = coef[cut:].reshape(3, -1).T/norm[-1]
            for i in np.flatnonzero(val[:39]):
                local = np.einsum('ati,it->ai', fields[i][int(view == 1)],
                                  native[i][int(view == 2)]@w)
                check(np.allclose(local.sum(-1)+x[i, :, :cut]@coef[:cut],
                                  scores[i], atol=1.e-9, rtol=0.), 'local sum')
                z['local'][j, i] = local
            for r in np.flatnonzero(val[h]):
                u, a, v, _ = z['swaps'][good[r]]
                b = z['alt'][good[r]]
                loc = z['local'][j]
                dc = loc[u, a]-loc[v, a]-loc[u, b]+loc[v, b]
                check(abs(dc[mask[r, 0]].sum()-designs[view][r, 0]@w.T.ravel()) < 1.e-9,
                      'double difference')
    return counts


def origins(top, valid):
    mapping = np.zeros_like(valid, dtype=int)
    for i, row in enumerate(valid):
        keep = np.flatnonzero(row)
        mapping[i, keep] = np.roll(keep, len(keep)//2)
    return np.where(top < 0, -1, np.take_along_axis(mapping, top, 1))


def measure(z, native, fields, truth, shared, mask, good, o, valid, cut_at):
    report, pairs = {}, {}
    h, a, k, _ = z['swaps'].T
    group = z['family'][h[good]]
    masks = region_masks(truth[h, a], truth[k, a], z['swaps'])[:, :2]
    for j, name in enumerate(ARMS):
        logit, local = z[name], z['local'][j]
        top = np.where(local.max(-1) > 0., local.argmax(-1), -1)
        hit = (top >= 0) & (np.take_along_axis(truth, np.maximum(0, top[..., None]), 2)[..., 0] == 0)
        alarm = logit[:39] >= 0.
        gap = logit[h, a]-logit[k, a]
        counter = 2.*(masks*(local[h, a]-local[k, a])[:, None]).sum(-1)
        alt = z['alt'][good]
        other = logit[h[good], alt]-logit[k[good], alt]
        out = dict(first=int(hit.sum()), joint=int((alarm & hit).sum()),
                   errors=er.alarm_counts(alarm, o), rank=int((gap > 0.).sum()),
                   flips=[int((gap > counter[:, t]).sum()) for t in range(2)],
                   natural=s.stats(gap[good]-other, group),
                   stable=s.stats(gap[good]-abs(other), group))
        report[name] = out
        pairs[name] = dict(gap=gap.tolist(), other=other.tolist())
        z[name+'_top'] = top
        if name in NO_SITE:
            continue
        view = view_key(name)
        source = origins(top, valid[:39]) if view == 2 else top
        z[name+'_origin'] = source
        actual = (source >= 0) & (np.take_along_axis(truth, np.maximum(0, source[..., None]), 2)[..., 0] == 0)
        out['actual'] = int(actual.sum())
        out['actual_alarm'] = int((actual & alarm).sum())
        out['lost_alert'] = [int(((logit[h, a] >= 0.) & (logit[h, a] < d)).sum())
                             for d in counter.T/2.]
        cells = []
        for m, i in enumerate(good):
            u, v, x, b = h[i], k[i], a[i], alt[m]
            cut, f = shared[m], z['fold'][u]
            matrix = z[f'{name}_coef_{f}'][cut_at:].reshape(3, -1).T/z[f'{name}_norm_{f}'][-1]
            diff = native[u][int(view == 2)][cut]-native[v][int(view == 2)][cut]
            q = fields[u][int(view == 1)]
            # interaction uses a matrix multiply. Only corresponding time channels contribute.
            cell = np.trace(interaction(diff@matrix, q[x][:, cut], q[b][:, cut], mask[m][:, cut]),
                            axis1=-2, axis2=-1)
            for t, action in enumerate((x, b)):
                delta = local[u, action]-local[v, action]
                check(np.allclose(cell[0, t], mask[m]@delta, rtol=0., atol=1.e-9), 'replay')
            cells.append(cell)
        cells = np.array(cells)
        z[name+'_cells'] = cells
        pairs[name]['cells'] = cells.tolist()
        for t, label in enumerate(('all', 'common', 'residual', 'shift', 'shift_residual')):
            pa, na = cells[:, t, 0].T
            pb, nb = cells[:, t, 1].T
            out[label] = dict(dd=s.stats(pa-pb, group), pos=s.stats(pa, group),
                              strict=s.stats(pa-np.maximum.reduce([abs(na), abs(pb), abs(nb)]), group))
        diff = cells[:, 2]-cells[:, 4]
        out['increment'] = s.stats(diff[:, 0, 0]-diff[:, 1, 0], group)
    return report, pairs


def tally(alarm, o, rows):
    a, f, t = (o[key] for key in ['active_block', 'fixed_block', 'contact'])
    return [int((alarm[rows] & m[rows]).sum()) for m in (a & ~f, a & f, ~a & f, ~(a | f | t), t)]


def summarize(z, o, base):
    core = np.arange(len(o['ids'])) < 39
    result = {}
    for panel, rows in [('core', core), ('extra', o['linked'] & ~core),
                        ('outside', ~o['linked']), ('whole', np.ones_like(core))]:
        logits = {k: z[k][rows] for k in (*ARMS, 'roll')}
        curves = er.by_component(dict(family=o['component'][rows], active_block=o['active_block'][rows]), logits)
        for k in logits:
            yes = z[k] >= 0.
            curves[k].update(alarm=tally(yes, o, rows), add=tally(yes & ~base, o, rows))
        result[panel] = dict(total=tally(np.ones_like(base), o, rows),
                             base=tally(base, o, rows), methods=curves)
    return result


def main(stage, out, data, cache, owner, site, model, moment, taps):
    torch.set_num_threads(3)
    check(pinned(out, taps) == bs.CACHE and pinned(out, cache) == CACHE, 'upstream')
    meta = json.loads((cache/'done.json').read_bytes())
    check(meta['data'] == digest(data/'done.json') and meta['field'] == digest(Path(field.__file__))
          and meta['script'] == digest(Path(obs.__file__)), 'source')
    bank = {}
    for key, value in meta['files'].items():
        check(digest(cache/key) == value, key)
        bank[Path(key).stem] = np.load(cache/key, mmap_mode='r', allow_pickle=False)
    ids, public = ir.public_inputs(data)
    valid = bank['valid']
    check(np.array_equal(bank['ids'], ids) and np.array_equal(bank['action'], public['action'][ids])
          and np.array_equal(valid, public['z'][ids, 48].reshape(len(ids), -1)>0.), 'observation')
    with load(out, owner, OWNER) as owners, load(out, model, MODEL) as ref:
        o = {k: owners[k] for k in ('ids', 'active_block', 'fold', 'component', 'linked',
                                     'fixed_block', 'contact', 'y')}
        check(np.array_equal(o['ids'], ids) and np.array_equal(ref['ids'], ids), 'source order')
        base = ref['hy'].astype(bool)
        geo = ref['geometry'].astype(bool)
    rows = np.arange(len(ids))
    allowed = {'core':rows < 39, 'linked':o['linked'], 'all':rows >= 0}[stage]
    check(o['linked'][:39].all() and o['linked'].sum() == 73 and
          np.array_equal(o['y'], o['fixed_block'] | o['active_block']), 'panel labels')
    aux = ~o['linked']
    check(not np.intersect1d(o['component'][aux], o['component'][:39]).size, 'separate assets')
    for key in ('z', 'rgb', 'pose'):
        endpoint = public[key][:39, 48]
        check(np.array_equal(endpoint, endpoint[::3].repeat(3, 0)), key)
    with ig.pp.artifact(out, site, ig.pp.SITE, 'sites.npz') as sites:
        for k in ('fold', 'component', 'contact'):
            check(np.array_equal(o[k][:39], sites[k]), k)
        truth = hc.sc.gf.sc.cs.classify(sites['masks_active'][:, None], sites['lower_m'], sites['upper_m'])
        swaps = sites['swap']
    h, x, k, other = swaps.T
    action = public['action'][ids[rows]]
    check(len(h) == 90 and np.array_equal(x, other) and (h//3 == k//3).all() and
          (action[h] == action[k]).all() and (o['fold'][h] == o['fold'][k]).all() and
          o['active_block'][h, x].all() and not o['y'][k, x].any(), 'paired action')
    free = ~o['y'] & ~o['contact']
    alt = np.array([bs.material_exchange.alternative(action[l], free[l] & free[r], j)
                    for l, j, r, _ in swaps])
    good = np.flatnonzero(alt >= 0)
    check(len(good) == 58, 'alternate coverage')
    act, fake = motions(action), motions(action, True)
    check((fake[h] == fake[k]).all(), 'pseudo order')
    z = dict(rows=rows, ids=ids[rows], fold=o['fold'][rows], family=o['component'][rows],
             active_block=o['active_block'][rows], swaps=swaps, alt=alt, fake=fake, act=act)
    shared, mask = labels(truth, valid[rows], swaps, alt, good)
    check(np.array_equal(bank['fake'], fake[..., 1:]), 'pseudo')
    native, fields, pools, mass = field.build(public, ids, rows[:39], valid[:39], action[:39],
                                            bank['fake'][:39], taps, None, ())
    for name, expected in zip(obs.VIEWS, pools):
        check(np.allclose(bank[name][:39], expected, rtol=0., atol=1.e-10), 'cache '+name)
    check(np.array_equal(bank['geometry'][:39, :, -3:], mass), 'query mass')
    del pools
    counts = learn(z, o, allowed, bank, fields, native, (shared, mask), good)
    paths, pairs = measure(z, native, fields, truth, shared, mask, good, o, valid,
                           bank['geometry'].shape[-1]+1)
    check(all(np.isfinite(v).all() for v in z.values()), 'complete')
    with ig.pp.artifact(out, moment, eh.M64, 'predictions.npz') as m64:
        state = {k: m64[k] for k in (*o, 'group', 'base', 'pre', 'coverage')}
        check(all(np.array_equal(state[k], o[k][aux]) for k in o), 'outside rows')
        scores = {k: z[k][aux] for k in (*ARMS, 'roll')}
        scores.update({'m64_'+k: m64[k] for k in ('gate', 'motion', 'geometry')})
    transfer = ig.evaluate(state, scores, action[aux])
    for k in scores:
        z['quota_'+k] = state['quota_'+k]
    transfer['micron'] = s.es.equal_length(state, action[aux], scores)
    curves = summarize(z, o, base)
    fits = {name: [z[f'{name}_diag_{f}'].tolist() for f in range(4)] for name in ARMS}
    z.update(o, baseline=base, reference=geo, allowed=allowed)
    files = {'physical.npz': save(out, 'physical.npz', **z)}
    seal(out, files=files, script=digest(Path(__file__)), inputs=digest(data/'done.json'),
         cache=CACHE, owner=OWNER, site=ig.pp.SITE, stage=stage, counts=counts, model=MODEL,
         moment=eh.M64, taps=bs.CACHE, fits=fits, paths=paths, curves=curves,
         transfer=transfer, swaps=swaps.tolist(), alternates=alt.tolist(),
         group=z['family'][h].tolist(), pairs=pairs, sites=z['sites'].tolist(),
         query=z['query_change'].tolist(), geometry_alarm=tally(geo, o, rows >= 0),
         scope='Development OOF only. No executed movement. No evaluation source in the fit.')


if __name__ == '__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))
