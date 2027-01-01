"""M74. Signed approach fields on the F3 development panel."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import scale_fit as scale, event_field as field, ray_motion
from .leverage import check, digest, pinned, seal
from .event_field import bs, ig, s, ir, save, er, hc

PARENT = '310774043726aa9140aadae10d016b385692f347fb3b9bc875412641388eb007'
ARMS = ('geometry', 'radial', 'signed', 'absolute', 'action', 'point', 'shared', 'shifted', 'rgbd')


def offsets(point, plane, action):
    ta = field.TIMES[None, :, None, None]*(action @ plane)[:, None, None, :]
    return ta/.20, (point @ plane)[None, None]/.20


def weights(q, valid, offset, arm):
    if arm == 'radial':
        return q
    a, p = offset
    delta = a-p
    if arm == 'absolute':
        delta = abs(delta)
    elif arm == 'action':
        delta = a
    elif arm == 'point':
        delta = -p
    elif arm == 'shared':
        delta = a-p[:, :, valid].mean(2, keepdims=True)
    else:
        check(arm in ('signed', 'shifted', 'rgbd'), 'unknown query')
    extra = np.moveaxis(q[..., None]*delta, -1, 2).reshape(len(q), -1, len(valid))
    return np.concatenate([q, extra], 1)


def measured(public):
    slots = [44, 36, 24, 48]
    z = public['z'][:, slots].astype(float).reshape(39, 4, 1560, 1)
    rgb = public['rgb'][:, slots].astype(float).reshape(39, 4, 1560, 3)/255.
    valid = (z[:, :-1] > 0.) & (z[:, -1:] > 0.)
    values = np.concatenate([rgb, np.arcsinh(z/.20)], -1)
    delta = np.concatenate([(values[:, :-1]-values[:, -1:])*valid, valid], -1)
    return delta.transpose(0, 2, 1, 3).reshape(39, 1560, 15)


def decompose(w, v, raw, theta):
    # Row order follows the original content locations.
    proj = raw@theta
    proj_mean = proj[v].mean(0)
    correction = w.sum(2)/v.sum()
    check(not w[:, :, ~v].any(), 'invalid mass')
    direct = np.einsum('ati,it->ai', w, proj)
    center = direct-np.einsum('ati,t->ai', w, proj_mean)
    recentered = direct-(correction @ proj.T)*v
    check(np.allclose(center.sum(1), recentered.sum(1), atol=1.e-9, rtol=0.), 'recentering')
    return np.stack([center, recentered, direct])


def collision_subset(w, offsets_by_row, swaps, alt, good, pos):
    flags = []
    for i, r in enumerate(good):
        h, a, _, _ = swaps[r]
        b = alt[r]
        u, p = offsets_by_row[h]
        delta = u-p
        opposite = (delta[a]*delta[b]).sum(-1) < 0.
        lo, hi = np.minimum(w[h][a], w[h][b]), np.maximum(w[h][a], w[h][b])
        same = opposite & (lo >= .8*hi) & (hi > 0.) & pos[i]
        flags.append([int(same.sum()), int((same & (lo >= .001)).sum())])
    return np.array(flags)


def train(z, geo, q, offsets_by_row, valid, hidden, rgbd):
    n = len(geo)
    check(np.array_equal(np.unique(z['fold']), np.arange(4)), 'folds')
    fits = {}
    for arm in ARMS:
        rows = []
        for i, v in enumerate(valid):
            if arm == 'geometry':
                rows.append(geo[i, :, :0])
                continue
            raw = rgbd[i] if arm == 'rgbd' else hidden[i]
            w = weights(q[i], v, offsets_by_row[i], arm)
            x = raw-raw[v].mean(0)
            if arm == 'shifted':
                x = s.pair_maps(x, v)
            rows.append((w@x).reshape(34, -1))
        bank = np.stack(rows)
        del rows
        logits = z[arm] = np.full((n, 34), np.nan)
        cells = z[arm+'_cells'] = np.zeros((n, 3, 34, valid.shape[1]))
        fits[arm] = []
        for fold in range(4):
            tr = z['fold'] != fold
            check(not np.intersect1d(z['family'][tr], z['family'][~tr]).size, 'asset overlap')
            x, norm = scale.features(geo, bank, tr)
            coef, diag = s.fit(x[tr], z['active_block'][tr], None)
            z[arm+'_norm_'+str(fold)] = norm
            z[arm+'_coef_'+str(fold)] = coef
            logits[~tr] = x[~tr]@coef
            amount = 0.
            if arm != 'geometry':
                cut = 1+geo.shape[-1]
                width = rgbd.shape[-1] if arm == 'rgbd' else hidden[0].shape[-1]
                theta = coef[cut:].reshape(-1, width).T/norm[-1]
                scalar = bank[:, :, :3*width]
                amount = float(np.einsum('ijk,ijk->i', scalar, scalar)[tr].mean()/34/norm[-1]**2)
                for i in np.flatnonzero(~tr):
                    v = valid[i]
                    raw = rgbd[i] if arm == 'rgbd' else hidden[i]
                    w = weights(q[i], v, offsets_by_row[i], arm)
                    if arm == 'shifted':
                        w[:, :, v] = np.roll(w[:, :, v], -(v.sum()//2), axis=2)
                    cells[i] = decompose(w, v, raw, theta)
                    base = x[i, :, :cut]@coef[:cut]
                    check(np.allclose(base+cells[i, 0].sum(-1), logits[i],
                                      rtol=0., atol=1.e-9), 'linear replay')
                    if arm == 'signed':
                        shifted = s.pair_maps(raw-raw[v].mean(0), v)
                        z['roll'][i] = base+np.einsum('ati,it->a', w, shifted@theta)
            fits[arm].append([*diag, amount])
            print(arm, fold, diag, flush=True)
            del x
        del bank
    return fits

def measure(z, truth, masks, good):
    swaps, alt = z['swaps'], z['alt']
    h, a, k, _ = swaps.T
    b = alt[good]
    positive = truth == 0
    report = {}
    y = z['active_block']
    o = {f:z[f] for f in ('active_block', 'fixed_block', 'contact')}
    keys = (*ARMS, 'roll')
    curves = er.by_component(z, {key:z[key] for key in keys})
    pn = field.region_masks(truth[h, a], truth[k, a], swaps)[:, :2]
    complete = masks.any(-1).all(-1)
    check(complete.sum() == 55 and positive.any(-1).sum() == 90, 'power')
    for name in keys:
        score = z[name]
        ga = score[h, a]-score[k, a]
        gb = score[h[good], b]-score[k[good], b]
        yes = score >= 0.
        row = report[name] = dict(alarm=er.alarm_counts(yes, o),
                                  request=er.alarm_counts(yes & (np.arange(34) == 0), o),
                                  history=int((ga > 0.).sum()), request_history=int(((ga > 0.) & (a == 0)).sum()),
                                  action=int((score[h[good], a[good]] > score[h[good], b]).sum()),
                                  gap=ga.tolist(), other=gb.tolist())
        if name in ('geometry', 'roll'):
            continue
        cells = z[name+'_cells']
        for j, label in enumerate(('center', 'raw', 'direct')):
            local = cells[:, j]
            top = np.where(local.max(-1) > 0., local.argmax(-1), -1)
            hit = (top >= 0) & np.take_along_axis(positive, top[..., None], -1)[..., 0]
            delta = local[h, a]-local[k, a]
            region = np.einsum('ri,rki->rk', delta, pn)
            other = local[h[good], b]-local[k[good], b]
            effects = np.stack([np.einsum('ri,rki->rk', d, masks)
                                for d in [delta[good], other]], axis=1)
            p, n = effects[:, 0].T
            pb, nb = effects[:, 1].T
            strict = p-np.maximum.reduce([abs(n), abs(pb), abs(nb)])
            row[label] = dict(top=int(hit.sum()), joint=int((yes & hit).sum()),
                              rank_after=[int((ga > 2.*r).sum()) for r in region.T],
                              lost=[[int(((s0 >= 0.) & (s0 < r)).sum()),
                                     int(((s0 < 0.) & (s0 >= r)).sum())]
                                    for r in region.T for s0 in (score[h, a],)],
                              effects=effects.tolist(), paired=region.tolist(),
                              strict=s.stats(strict[complete], z['family'][h[good]][complete]))
            z[name+'_'+label+'_top'] = top
        check(np.isfinite(score).all() and y.shape == score.shape, 'finite score')
    return report, curves


def main(out, data, cache, core, taps, sites):
    torch.set_num_threads(3)
    check(pinned(out, cache) == scale.CACHE and pinned(out, core) == PARENT and
          pinned(out, taps) == bs.CACHE, 'inputs')
    ids, public = ir.public_inputs(data)
    public = {k:v[:39] for k, v in public.items()}
    check(np.array_equal(ids[:39], np.arange(39)), 'order')
    sensors = ray_motion.estimate(dict(public, valid=public['z'] > 0))
    valid, action = sensors.valid, sensors.action
    meta = json.loads((cache/'done.json').read_bytes())
    check(meta['data'] == digest(data/'done.json') and
          digest(cache/'geometry.npy') == meta['files']['geometry.npy'], 'geometry')
    geo = np.load(cache/'geometry.npy', allow_pickle=False)[:39]
    with ig.pp.artifact(out, core, PARENT, 'physical.npz') as base:
        z = {k:base[k][:39] for k in ('family', 'fold', 'active_block', 'fixed_block', 'contact')}
        z.update(swaps=base['swaps'], alt=base['alt'], roll=np.full((39, 34), np.nan))
        ref = {k:base[k][:39] for k in ('geometry', 'plain')}
    with ig.pp.artifact(out, sites, ig.pp.SITE, 'sites.npz') as label:
        check(np.array_equal(z['swaps'], label['swap']) and
              np.array_equal(z['family'], label['component']), 'supervision')
        truth = hc.sc.gf.sc.cs.classify(label['masks_active'][:, None], label['lower_m'], label['upper_m'])
    good = np.flatnonzero(z['alt'] >= 0)
    check(len(good) == 58, 'paired')
    _, masks = field.labels(truth, valid, z['swaps'], z['alt'], good)
    meta = json.loads((taps/'done.json').read_bytes())
    q, vectors, hidden = [], [], []
    for i, v in enumerate(valid):
        name = f'{i:03d}.pt'
        hidden.append(s.hidden(field.core_taps.read(taps/name, meta['files'][name], meta['shape'][1:])))
        q.append(field.query(sensors.point[i], v, action[i]))
        vectors.append(offsets(sensors.point[i], sensors.plane[i], action[i]))
    for h, _, k, _ in z['swaps']:
        check(np.array_equal(q[h], q[k]) and
              all(np.array_equal(u, v) for u, v in zip(vectors[h], vectors[k])), 'equal endpoint')
    flags = collision_subset(q, vectors, z['swaps'], z['alt'], good, masks[:, 0])
    fits = train(z, geo, q, vectors, valid, hidden, measured(public))
    for name, old in [('geometry', 'geometry'), ('radial', 'plain')]:
        check(np.allclose(z[name], ref[old], atol=1.e-8, rtol=0.), 'M73 replay '+name)
    report, curves = measure(z, truth, masks, good)
    check(all(np.isfinite(x).all() for x in z.values()), 'finite')
    sha = save(out, 'direction.npz', **z)
    seal(out, files={'direction.npz':sha}, inputs=digest(data/'done.json'), core=PARENT,
         taps=bs.CACHE, site=ig.pp.SITE, cache=scale.CACHE, script=digest(Path(__file__)),
         fits=fits, methods=report, curves=curves, flags=flags.tolist(),
         swaps=z['swaps'].tolist(), alt=z['alt'].tolist(), group=z['family'][z['swaps'][:, 0]].tolist(),
         sites=masks.sum(-1).tolist(), scope='Development F3. No execution or unseen test.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
