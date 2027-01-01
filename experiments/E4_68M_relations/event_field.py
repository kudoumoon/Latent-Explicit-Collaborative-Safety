"""M72. Local history, queried at three positions of a candidate motion."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from . import event_swap as s
from .event_swap import (bs, eh, er, hc, ig, ir, region_masks, motions, core_taps, save)
from .leverage import check, load, pinned, digest, seal, OWNER

ARMS = ('full', 'raw', 'plain', 'reverse', 'pseudo', 'shifted', 'geometry', 'broadcast')
TIMES = np.array([.25, .5, 1.])


def query(point, valid, action):
    """Per action × time × site. An invalid sample carries exactly zero mass."""
    _, sig, vh = np.linalg.svd(action.astype(float), full_matrices=False)
    check(sig[1] > 1.e-6 and sig[2] < 1.e-6 and valid.any(), 'planar geometry')
    pts = point@vh.T
    offset = (action@vh[:2].T)[:, None, :]*TIMES[None, :, None]
    diff = pts[None, None, :, :2]-offset[:, :, None, :]
    d2 = (diff*diff).sum(-1)+np.maximum(abs(pts[:, 2])-.30, 0.)**2
    w = np.exp(-.5*d2/.20**2)*valid
    return w/(1.+w.sum(-1, keepdims=True))


def build(public, ids, rows, valid, action, fake, taps, cap, batches):
    sub = {k: v[ids[rows]] for k, v in public.items()}
    obs = hc.ae.ct.al.c.ray.estimate(dict(sub, valid=sub['z'] > 0))
    check(np.array_equal(obs.valid, valid) and np.array_equal(obs.action, action), 'observations')
    meta = json.loads((taps/'done.json').read_bytes())
    def states():
        for i in range(39):
            name = f'{i:03d}.pt'
            yield s.hidden(core_taps.read(taps/name, meta['files'][name], meta['shape'][1:]))
        for i, (h, buf) in enumerate(ir.stream(ids[rows[39:]], (cap, *batches))):
            check(h == ids[rows[39+i]], 'transfer order')
            if i % 15 == 0:
                print('transfer', i+1, flush=True)
            yield s.hidden(buf[0])
    native, fields, pools, mass = [], [], [], []
    for i, grid in enumerate(states()):
        q = query(obs.point[i], valid[i], action[i])
        p = query(obs.point[i], valid[i], fake[i])
        mu = grid[valid[i]].mean(0)
        x = grid-mu
        moved = s.pair_maps(x, valid[i])
        if i < 39:
            native.append((x, moved))
            fields.append((q, p))
        mass.append(q.sum(-1))
        pools.append((q@x, p@x, q@moved, mass[-1][..., None]*mu))
    check(len(pools) == len(rows), 'panel')
    return native, fields, [np.array(k).reshape(len(rows), 34, -1) for k in zip(*pools)], np.array(mass)


def labels(truth, valid, swaps, alt, good):
    h, a, k, _ = swaps[good].T
    b = alt[good]
    check(np.array_equal(valid[h], valid[k]) and
          np.array_equal(truth[h, a] != 3, truth[k, a] != 3), 'active region')
    shared = (truth[h, a] != 3) & valid[h]
    stable = shared & (truth[k, a] == 1) & (truth[h, b] == 1) & (truth[k, b] == 1)
    return shared, np.stack([stable & (truth[h, a] == 0), stable & (truth[h, a] == 1)], 1)


def interaction(delta, qa, qb, mask):
    """Compute sums for P,N. Delta has already been limited to the active sites."""
    mean = np.zeros(delta.shape[1]) if not len(delta) else delta.mean(0)
    all_q = np.stack([qa, qb])
    total = (all_q[:, None]*mask[None, :, None])@delta
    common = (all_q[:, None]*mask[None, :, None]).sum(-1)[..., None]*mean
    moved = (all_q[:, None]*mask[None, :, None])@np.roll(delta, len(delta)//2, axis=0)
    return np.stack([total, common, total-common, moved, moved-common])


def contrasts(native, fields, shared, mask, swaps, alt, good, view):
    j, u = int(view == 2), int(view == 1)
    # Only the P double difference enters the training design. Diagnostics later
    # contract the same calculation with fitted coefficients on unseen folds.
    inputs, size = [], []
    for m, i in enumerate(good):
        h, a, k, _ = swaps[i]
        b = alt[i]
        cut = shared[m]
        q = fields[h][u]
        check(np.array_equal(q, fields[k][u]), 'history-dependent current geometry')
        dq = q[a]-q[b]
        left, right = native[h][j], native[k][j]
        diff = left[cut]-right[cut]
        where = mask[m, 0, cut]
        x = dq[:, cut][:, where]
        d = x@diff[where]
        common = x.sum(-1)[:, None]*diff.mean(0) if len(diff) else np.zeros_like(d)
        inputs.append([d.ravel(), (d-common).ravel()])
        size.append([float(np.linalg.norm(x)), *x.sum(-1).tolist()])
    return np.array(inputs), np.array(size)


def view_key(name):
    return {'pseudo': 1, 'shifted': 2, 'broadcast': 3}.get(name, 0)


def learn(z, geo, index, rows, pools, mass, fields, native, mask4, good):
    shared, mask = mask4
    h = z['swaps'][good, 0]
    designs = {}
    for view in range(3):
        designs[view], size = contrasts(native, fields, shared, mask, z['swaps'], z['alt'], good, view)
        if view == 0:
            z['query_change'] = size
    z['sites'] = np.column_stack([shared.sum(1), mask.sum(2)])
    z['local'] = np.zeros((len(ARMS), 39, 34, shared.shape[-1]))
    fold = z['fold']
    n = len(rows)
    for f in range(4):
        tr = (fold != f) & (np.arange(n) < 39)
        val = (fold == f)
        check(not np.intersect1d(z['family'][tr], z['family'][val]).size, 'exposure')
        take = eh.selection(index, np.arange(39), fold, f, True)
        other = rows[39:][val[39:]]
        # Transfer index uses original row ids, not compact ids.
        extra = np.array([np.flatnonzero((index[:, 0] == i) & (index[:, 1] == f)).item()
                          for i in other], dtype=int)
        active = tr | val
        check(np.array_equal(index[np.r_[take, extra], 0], rows[active]) and
              (index[np.r_[take, extra], 1] == f).all(), 'front end')
        g = np.concatenate([np.array([s.geometry(geo[i])[1] for i in np.r_[take, extra]]),
                            mass[active]], -1)
        for j, name in enumerate(ARMS):
            view = view_key(name)
            bank = pools[view][active]
            if name == 'geometry':
                bank = bank[..., :0]
            x, norm = s.design(g, bank, tr[active])
            diff = None
            if name not in ('plain', 'broadcast', 'geometry'):
                diff = designs[view][tr[h], int(name != 'raw')]/norm[-1]
                if name == 'reverse':
                    diff = -diff
            coef, diag = s.fit(x[tr[active]], z['active_block'][tr], diff)
            z[f'{name}_coef_{f}'] = coef
            z[f'{name}_norm_{f}'] = norm
            z[f'{name}_diag_{f}'] = np.array(diag)
            print(f, name, diag, flush=True)
            scores = z.setdefault(name, np.full((n, 34), np.nan))
            scores[val] = x[val[active]]@coef
            if name == 'full':
                # Additional deployment intervention required by the common transfer scorer.
                rolled = z.setdefault('roll', np.full((n, 34), np.nan))
                rolled[val] = x[val[active], :, :12]@coef[:12]+pools[2][val]@coef[12:]/norm[-1]
            if name in ('geometry', 'broadcast'):
                continue
            w = coef[1+g.shape[-1]:].reshape(3, -1).T/norm[-1]
            for i in np.flatnonzero(val[:39]):
                local = np.einsum('ati,it->ai', fields[i][int(view == 1)],
                                  native[i][int(view == 2)]@w)
                check(np.allclose(local.sum(-1)+x[i, :, :12]@coef[:12],
                                  scores[i], atol=1.e-9, rtol=0.), 'local sum')
                z['local'][j, i] = local
            for r in np.flatnonzero(val[h]):
                u, a, v, _ = z['swaps'][good[r]]
                b = z['alt'][good[r]]
                loc = z['local'][j]
                dc = loc[u, a]-loc[v, a]-loc[u, b]+loc[v, b]
                check(abs(dc[mask[r, 0]].sum()-designs[view][r, 0]@w.T.ravel()) < 1.e-9,
                      'double difference')

def measure(z, native, fields, truth, shared, mask, good, o):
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
        if name in ('geometry', 'broadcast'):
            continue
        view = view_key(name)
        cells = []
        for m, i in enumerate(good):
            u, v, x, b = h[i], k[i], a[i], alt[m]
            cut, f = shared[m], z['fold'][u]
            matrix = z[f'{name}_coef_{f}'][12:].reshape(3, -1).T/z[f'{name}_norm_{f}'][-1]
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


def transfer_scores(z):
    return {k: z[k][39:] for k in (*ARMS, 'roll')}


def main(out, data, bank, owner, exposure, site, moment, train, taps, cap, *batches):
    torch.set_num_threads(3)
    check(pinned(out, exposure) == eh.EXPOSURE and pinned(out, train) == ir.PINS['fit']
          and pinned(out, taps) == bs.CACHE, 'upstream')
    pins = json.loads((train/'done.json').read_bytes())['batches'][1:]
    check([digest(cap/'done.json'), *(pinned(out, d) for d in batches)] == pins, 'captures')
    check(digest(exposure/'geometry.npy') ==
          json.loads((exposure/'done.json').read_bytes())['files']['geometry.npy'], 'geometry')
    geo = np.load(exposure/'geometry.npy', mmap_mode='r')
    with load(out, bank, hc.sc.gf.BANK) as src, load(out, owner, OWNER) as owners:
        o = {k: owners[k] for k in ('ids', 'active_block', 'fold', 'component', 'linked',
                                     'fixed_block', 'contact', 'y')}
        ids, public = ir.public_inputs(data)
        check(np.array_equal(ids, o['ids']) and np.array_equal(ids, src['ids']) and
              np.array_equal(o['fold'], src['fold']) and np.array_equal(ids[:39], np.arange(39)), 'ids')
        index, valid = src['index'], src['valid']
    aux = np.flatnonzero(~o['linked'])
    rows = np.r_[np.arange(39), aux]
    check(len(aux) == 89 and not np.intersect1d(o['component'][aux], o['component'][:39]).size,
          'transfer isolation')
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
    native, fields, pools, mass = build(public, ids, rows, valid[rows], action, fake[..., 1:],
                                       taps, cap, batches)
    for i, j in zip(h, k):
        check(np.array_equal(fields[i][0], fields[j][0]), 'terminal query')
    learn(z, geo, index, rows, pools, mass, fields, native, (shared, mask), good)
    paths, pairs = measure(z, native, fields, truth, shared, mask, good, o)
    check(all(np.isfinite(v).all() for v in z.values()), 'complete')
    with ig.pp.artifact(out, moment, eh.M64, 'predictions.npz') as m64:
        state = {k: m64[k] for k in (*o, 'group', 'base', 'pre', 'coverage')}
        check(all(np.array_equal(state[k], o[k][aux]) for k in o), 'transfer rows')
        scores = transfer_scores(z)
        scores.update({'m64_'+k: m64[k] for k in ('gate', 'motion', 'geometry')})
    transfer = ig.evaluate(state, scores, action[39:])
    for k in scores:
        z['quota_'+k] = state['quota_'+k]
    transfer['micron'] = s.es.equal_length(state, action[39:], scores)
    curves = dict(f3=er.by_component(dict(family=z['family'][:39], active_block=z['active_block'][:39]),
                                     {k: z[k][:39] for k in ARMS}),
                  transfer=er.by_component(dict(family=z['family'][39:], active_block=z['active_block'][39:]),
                                           scores))
    fits = {name: [z[f'{name}_diag_{f}'].tolist() for f in range(4)] for name in ARMS}
    files = {'physical.npz': save(out, 'physical.npz', **z)}
    seal(out, files=files, script=digest(Path(__file__)), inputs=digest(data/'done.json'),
         bank=hc.sc.gf.BANK, owner=OWNER, site=ig.pp.SITE, train=ir.PINS['fit'], exposure=eh.EXPOSURE,
         moment=eh.M64, taps=bs.CACHE, pins=pins, fits=fits, paths=paths, curves=curves,
         transfer=transfer, swaps=swaps.tolist(), alternates=alt.tolist(),
         group=z['family'][h].tolist(), pairs=pairs, sites=z['sites'].tolist(),
         query=z['query_change'].tolist(), scope='Development. No physical execution or online labels.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
