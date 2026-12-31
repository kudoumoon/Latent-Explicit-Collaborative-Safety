"""M32. Intervene only at the frozen M31 readout. OUT DATA FIT CACHE SITE ROOT."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp
import torch

from . import core_taps, event_fit as fit, material_exchange, material_targets as mt
from .leverage import check, digest, load, pinned, seal
from .probe_edit import classify
from .signature_targets import save

TRAIN = 'e35e5bd401c8b02710146ea464b10420cffc17ded8eccf5e9a489c77cbbdfc97'
SITE = 'ab7b162755b56ecdeb1a19a40a439448bd43851217f53d9bee6a0f6506913812'
CACHE = '3ce25c98c4c05bcaa8229feeeeee0cbc105e2c0033b57def4b5095c6cdb3ce4d'
T = np.array([[48, 44], [48, 36], [48, 24]])
SIGN = np.array([-1., 1.])[:, None]


def zones(left, right, label):
    check(np.array_equal(left[:, :, 0], right[:, :, 0]), 'different last surface')
    now = np.zeros_like(left)
    now[:, :, 0] = True
    check(np.array_equal(label != 3, left[:, 0, 0]), 'wrong centre index')
    return dict(all=np.ones_like(now), current=now, old=~now,
                both=left & right, onset=left & ~right, offset=right & ~left,
                neither=~(left | right), union=left | right,
                past_both=~now & left & right, past_neither=~now & ~(left | right),
                current_actor=now & left, current_other=now & ~left,
                penetrating=now & (label[:, None, None] == 0),
                separated=now & (label[:, None, None] == 1),
                ambiguous=now & (label[:, None, None] == 2))


def exchange(q, diff, mask, against=None):
    """One recipient. Amount = original minus replacement on the left, opposite on right."""
    mass = (q*mask).sum(-1, keepdims=True)
    if against is None:
        fraction = 1.
    else:
        shared = np.minimum(mass, (q*against).sum(-1, keepdims=True))
        fraction = np.divide(shared, mass, out=np.zeros_like(mass), where=mass > 0)
    return (SIGN*q*diff*mask*fraction).sum((-1, -2)), (mass*fraction)[..., 0]


def gap(x, y):
    return np.stack([logsumexp(x[:, j:], -1)-logsumexp(y[:, j:], -1) for j in (1, 4)], -1)


def evaluate(q, v, raw, masks):
    l, r = q
    vl, vr = v
    x, y = raw
    diff = vl-vr
    pools = dict(pre=gap(x, y), content=(SIGN*(l+r)*diff/2).sum((-1, -2)),
                 allocation=(SIGN*(l-r)*(vl+vr)/2).sum((-1, -2)))
    rivals = [('union', 'neither'), ('penetrating', 'separated'),
              ('current_actor', 'current_other'), ('past_both', 'past_neither')]
    tasks = [(key, key, None) for key in masks]
    for i, j in rivals:
        tasks.extend([('equal_'+i, i, j), ('equal_'+j, j, i)])
    for name, key, rival in tasks:
        edits, mass = zip(*(exchange(w, diff, masks[key], masks.get(rival)) for w in q))
        a, b = x.copy(), y.copy()
        a[:, 4:] -= edits[0]
        b[:, 4:] += edits[1]
        pools[name] = gap(a, b)
        pools[name+'_edits'] = np.stack(edits, 1)
        pools[name+'_mass'] = np.stack(mass, 1)
    for i, j in rivals:
        check(np.allclose(pools['equal_'+i+'_mass'], pools['equal_'+j+'_mass'],
                          rtol=1.e-10, atol=1.e-15), 'unequal dose')
    for keys in [('current', 'old'), ('both', 'onset', 'offset', 'neither'),
                 ('penetrating', 'separated', 'ambiguous', 'current_other', 'old')]:
        check(np.allclose(sum(pools[k+'_edits'] for k in keys), pools['all_edits'],
                          atol=1.e-10, rtol=0), 'partition')
    check(np.allclose(pools['all_edits'].mean(1), pools['content'], atol=1.e-10, rtol=0),
          'content effect')
    return pools


def stats(pools, groups):
    result = {}
    for key in pools:
        if not key.endswith('_mass'):
            continue
        name = key[:-5]
        mass = pools[key].mean((1, 2, 3))
        change = pools['pre']-pools[name]
        by_group = np.stack([change[groups == i].mean(0) for i in np.unique(groups)])
        result[name] = dict(pairs=len(groups), support=int((mass > 0).sum()), mass=float(mass.mean()),
                            mean=change.mean(0).tolist(), decreased=(change > 1.e-10).sum(0).tolist(),
                            increased=(change < -1.e-10).sum(0).tolist(),
                            before=(pools['pre'] > 0).sum(0).tolist(),
                            after=(pools[name] > 0).sum(0).tolist(),
                            components=len(by_group), macro=by_group.mean(0).tolist(),
                            macro_positive=(by_group > 1.e-10).sum(0).tolist())
    return result


def actors(root, x):
    pack = mt.Pack(root)
    masks = []
    for i, (prefix, key, _) in enumerate(mt._roster(pack, x['action'][:39])):
        with pack.member(prefix+'object_poses/'+key+'.npz') as f, np.load(f) as z:
            actor = z['active_id'].item()
        with pack.member(prefix+'instance_masks/'+key+'.npz') as f, np.load(f) as z:
            arr = z['instance'][T, 6::12, 6::12]
        masks.append(((arr == actor) & (x['z'][i, T] > 0)).reshape(3, 2, -1))
    return np.stack(masks)


def panel(x, z, fold, mask):
    for key in ('z', 'rgb', 'pose'):
        obs = x[key][:39, 48]
        check(np.array_equal(obs, obs[::3].repeat(3, 0)), 'terminal '+key)
    check(np.array_equal(x['k'][:39], x['k'][:39:3].repeat(3, 0)), 'camera')
    check(np.array_equal(mask[:, 0, 0], z['masks_active']), 'centre mask')
    h, a, k, b = z['swap'].T
    code, free = z['code'], (z['code'] == 0) & ~z['contact']
    check(len(h) == 90 and np.array_equal(fold, z['fold']) and np.array_equal(a, b)
          and (h//3 == k//3).all() and (fold[h] == fold[k]).all()
          and (code[h, a] == 2).all() and (code[k, b] == 0).all(), 'case identities')
    alt = np.array([material_exchange.alternative(x['action'][i], free[i] & free[j], d)
                    for i, d, j, _ in z['swap']])
    return h, a, k, alt


@torch.no_grad()
def project(out, cache, train, x, fold, raw):
    check(pinned(out, cache) == CACHE, 'cache receipt')
    meta = json.loads((cache/'done.json').read_bytes())
    dev = fit.read.ir.tr.base.setup()
    pins = json.loads((train/'done.json').read_bytes())['files']
    rows = [None]*len(fold)
    taps = list(fit.read.ir.wb.TAPS)
    check(taps == meta['frame_ids'] and T[:, 1].tolist() == fit.read.HISTORY, 'taps')
    err = 0.
    calc64 = raw.copy()
    for f in range(4):
        name = f'weights_{f}.npz'
        check(digest(train/name) == pins[name], 'weight digest')
        with np.load(train/name) as w:
            theta = w['joint_gh_theta']
            coeff = theta[6:].reshape(-1, 2)
            check(not coeff[24:, 0].any(), 'fixed scores depend on hidden')
            w_local = coeff[24:, 1]/w['local_scale']
            direction = torch.as_tensor(w_local, device=dev)
            for i in np.flatnonzero(fold == f):
                check(i in w['test'] and i not in w['train'], 'fold contamination')
                n = f'{i:03d}.pt'
                buffer = core_taps.read(cache/n, meta['files'][n], meta['shape'][1:])
                native = fit.read.ir.wb.select(buffer[None], np.arange(1), dev)[0]
                val = (native.double() @ direction).cpu().numpy()[np.searchsorted(taps, T)]
                pooled = fit.read.read(i, x, native)['local'].astype(float)
                del native, buffer
                action = x['action'][i]
                q, geo = fit.read.weights(x['z'][i], x['k'][i], action)
                q = q.transpose(2, 0, 1, 3)
                on = np.concatenate([(u-w[key+'_mean'])/w[key+'_scale'] for u, key in
                                     [(fit.movement(action), 'movement'), (geo, 'geom')]], -1)
                prior = (on @ coeff[:24]).transpose(0, 2, 1)+theta[:6].reshape(2, 3)
                prior[:, 1] -= w['local_mean'] @ w_local
                calc = prior.copy()
                calc[:, 1] += (SIGN*q*val).sum((-1, -2))
                calc64[i, :, 1:] = calc.reshape(len(action), 6)
                # M30 accumulated at the original FP32 precision before the FP64 linear readout.
                exact = prior.copy()
                exact[:, 1] += pooled @ w_local
                error = float(np.max(np.abs(exact.reshape(len(action), 6)-raw[i, :, 1:])))
                check(np.isfinite(error) and error < 1.e-5, 'replay '+str(error))
                err = max(error, err)
                rows[i] = q, val, prior
    return *map(np.stack, zip(*rows)), err, calc64


def main(out, data, train, cache, site, root):
    ids, x = fit.read.ir.public_inputs(data)
    with load(out, train, TRAIN) as w:
        check(np.array_equal(ids, w['ids']) and np.array_equal(ids[:39], np.arange(39))
              and np.array_equal(w['action'], x['action'][ids]), 'input order')
        fold, raw = w['fold'][:39], w['joint_gh_conditional'][:39]
    q, v, prior, error, raw64 = project(out, cache, train, x, fold, raw)
    mask = actors(root, x)
    check(pinned(out, site) == SITE and digest(site/'sites.npz') ==
          json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'site manifest')
    with np.load(site/'sites.npz') as z:
        h, a, k, alt = panel(x, z, fold, mask)
        component = z['component'][h]
        label = classify(mask[h, 0, 0], z['lower_m'][h, a], z['upper_m'][h, a])
    arrays = dict(h=h, a=a, k=k, alt=alt, component=component, label=label, mask=mask,
                  raw=raw, raw64=raw64, projection=v, prior=prior, fold=fold)
    targets = zones(mask[h], mask[k], label)
    reports = {}
    for mode, use, acts in [('main', np.ones(len(h), bool), a), ('free', alt >= 0, alt)]:
        if not use.any():
            reports[mode] = dict(pairs=0)
            continue
        left, right, act = h[use], k[use], acts[use]
        ix, jx = (left, act), (right, act)
        effects = evaluate((q[ix], q[jx]), (v[left], v[right]), (raw[ix], raw[jx]),
                           {i: u[use] for i, u in targets.items()})
        check(np.allclose((raw64[ix]-raw64[jx])[:, 4:], effects['content']+effects['allocation']
                          +(prior[ix]-prior[jx])[:, 1], rtol=0., atol=1.e-10), 'total accounting')
        arrays.update({mode+'_'+key: val for key, val in effects.items()})
        reports[mode] = stats(effects, component[use])
        # Bound the effect of projected summation order on all reported signs.
        check64 = evaluate((q[ix], q[jx]), (v[left], v[right]), (raw64[ix], raw64[jx]),
                           {i: u[use] for i, u in targets.items()})
        for key, report in reports[mode].items():
            report['order_flips'] = ((effects[key] > 0) != (check64[key] > 0)).sum(0).tolist()
        reports[mode]['all']['pre_flips'] = ((effects['pre'] > 0) !=
                                             (check64['pre'] > 0)).sum(0).tolist()
    if (alt >= 0).any():
        keep = alt >= 0
        for name in reports['main']:
            changed = arrays['main_pre'][keep]-arrays['main_'+name][keep]
            other = arrays['free_pre']-arrays['free_'+name]
            reports['main'][name]['action_control'] = dict(
                pairs=int(keep.sum()), change=changed.mean(0).tolist(),
                change_control=other.mean(0).tolist(),
                abs_control=np.abs(other).mean(0).tolist(),
                larger=(changed > np.abs(other)+1.e-10).sum(0).tolist())
    pin = save(out, 'cases.npz', **arrays)
    seal(out, script=digest(Path(__file__)), files={'cases.npz': pin}, model=TRAIN,
         site=SITE, cache=CACHE, f3=mt.MANIFEST, replay=error, effects=reports,
         projection_roundoff=float(np.max(np.abs(raw64-raw))),
         scores=['all log odds', 'active vs none log odds'],
         max_allocated=torch.cuda.max_memory_allocated(),
         scope='Frozen readout swaps. Mask centre tags are offline only. No physical intervention.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
