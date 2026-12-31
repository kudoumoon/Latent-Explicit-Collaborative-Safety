"""M38 post-fit scorer. OUT FIT DATA TRANSFER DENSITY SITE CLOCK ARM MATCHECK OWNER."""
import json
from pathlib import Path
import sys

import numpy as np

from . import aligned_score as sc, optional_link as op
from .leverage import load, check, pinned, digest, seal, OWNER, SEEDS
from .signature_targets import save

F2 = '57c08e5bf7c77a2377df0564323b7c222be1cb083adbaec2453c0dfdb8752ac4'
AUDIT = '9cd5acf5cfa0d9dbf80ed82633acbf1e651cf06add9ea6a77d6b61010f9a7068'


def macro(value, component, condition):
    check(value.shape == condition.shape and np.isfinite(value).all(), 'strata')
    result = []
    for k in np.unique(component):
        use = (component == k)[:, None] & condition
        if use.any():
            result.append([int(k), float(value[use].mean())])
    return dict(n=int(condition.sum()), means=result,
                mean=float(np.mean([m for _, m in result])) if result else None)


def coverage(point, row, site, valid, truth):
    """All points expressed in t48 coordinates. Rows are [history,time,site,xyz]."""
    j = np.arange(1560)
    near = np.empty(truth.shape[:-1], bool)
    for lo in range(0, len(row), 256):
        sel = slice(lo, lo+256)
        k = site[sel, None]
        window = (abs(j//52-k//52) <= 7) & (abs(j%52-k%52) <= 7)
        d = point[row[sel]]-truth[sel, :, None, :]
        usable = valid[row[sel]] & window[:, None]
        near[sel] = np.any(usable & ((d*d).sum(-1) <= op.LABEL_RADIUS**2), -1)
    return near


def physical(x, source, ids, fit, z, obj, arm, audit, loc):
    ah, aj = np.nonzero(obj['mask'])
    bh, bj = np.nonzero(arm['active'])
    check(len(ah) == 4065 and len(bh) == 4400 and np.array_equal(audit['hist'], ah)
          and np.array_equal(audit['site'], aj), 'point order')
    f2 = np.searchsorted(ids, arm['index'])
    check(np.array_equal(ids[f2], arm['index']) and (f2 >= 39).all(), 'history order')
    row, site = np.r_[ah, f2[bh]], np.r_[aj, bj]
    component = np.r_[loc['component'][ah], arm['component'][bh]]
    truth = np.concatenate([obj['past'][ah, :, aj], arm['delta'][bh, :, bj]+
                            arm['xyz'][bh, bj][:, None]])
    visibility = np.vstack([audit['visibility'], arm['visibility'][bh, :, bj]])
    check(np.isfinite(truth).all() and (visibility >= 0).all(), 'scoring targets')
    times = [24, 36, 42]
    v, u = np.divmod(np.arange(1560), 52)
    ray = np.stack([u*12+6, v*12+6, np.ones_like(u)], -1) @ np.linalg.inv(x['k']).transpose(0, 2, 1)
    dep = x['z'][:, times].reshape(len(ids), 3, -1).astype(float)
    observed = ray[:, None]*dep[..., None]
    near = coverage(observed, row, site, dep > 0, truth)
    profile = dict(F3=np.arange(len(row)) < len(ah),
                   F2_remote=np.r_[np.zeros(len(ah), bool), arm['remote'][bh]],
                   F2_related=np.r_[np.zeros(len(ah), bool), ~arm['remote'][bh]])
    offset = truth-source.point[row, site][:, None]
    rates = []
    for k in range(4):
        with np.load(fit/f'weights_{k}.npz') as w:
            check(np.array_equal(w['tr'], np.flatnonzero(z['fold'][:39] != k)) and
                  np.array_equal(w['inference'], np.flatnonzero(z['fold'] == k)), 'fold isolation')
            rates.append(w['rate'])
    const = np.stack(rates)[z['fold'][row]]
    per = dict(row=row, site=site, comp=component, near=near, visibility=visibility,
               offset=offset, reference=const)
    for a in op.ARMS:
        per[a+'_support'] = z[a+'_prob'][row, :, site].astype(float)
        for m in op.MODES:
            key = a+'_'+m
            per[key+'_err'] = np.linalg.norm(z[key][row, :, site]-offset, axis=-1)*1000
    results = {}
    for part, flag in profile.items():
        mask = np.broadcast_to(flag[:, None], near.shape)
        splits = dict(all=mask, near=mask & near, absent=mask & ~near,
                      observed=mask & (visibility == 5), closer=mask & (visibility == 2),
                      **{str(t): mask & (np.arange(3) == i) for i, t in enumerate(times)})
        scores = dict(support=macro(near, component, mask))
        for name, v in per.items():
            if name == 'reference' or name.endswith('_support'):
                scores[name] = macro((v-near)**2, component, mask)
            if name.endswith('_err'):
                scores[name] = {k: macro(v, component, filt) for k, filt in splits.items()}
        results[part] = scores
    return results, per


def alarms(pred, base, y, contact, select):
    legal = ~y & ~contact
    def counts(bits):
        return [int((bits & label & select).sum()) for label in (y, legal, contact)]
    return dict(n=counts(np.ones_like(y)), errors=counts(pred != y),
                gained=counts(pred & ~base), lost=counts(base & ~pred))


def main(out, fit, data, ref, density, site, clock, arms, mat, owner):
    ids, x = op.al.c.ir.public_inputs(data)
    x = {k: v[ids] for k, v in x.items()}
    meta = json.loads((fit/'done.json').read_bytes())
    key = pinned(out, fit)
    check(meta['script'] == digest(Path(op.__file__)) and meta['fit'] == op.al.c.ir.PINS['fit']
          and meta['clock'] == op.al.CLOCK and meta['site'] == op.al.c.SITE, 'training')
    for name, code in meta['files'].items():
        check(digest(fit/name) == code, 'checkpoint')
    for d, code, item in ((site, op.al.c.SITE, 'sites.npz'), (clock, op.al.CLOCK, 'material.npz')):
        check(pinned(out, d) == code and digest(d/item) ==
              json.loads((d/'done.json').read_bytes())['files'][item], 'label hash')
    with (load(out, ref, op.al.c.ir.PINS['fit']) as parent,
          load(out, arms, F2) as f2, load(out, mat, AUDIT) as seen,
          load(out, owner, OWNER) as o, np.load(fit/'cases.npz') as z,
          np.load(site/'sites.npz') as loc, np.load(clock/'material.npz') as obj):
        ctx = sc.sw.context(out, parent, density, dict(ids=ids))
        valid = parent['valid_site'][ids]
        check(np.array_equal(ids, o['ids']) and np.array_equal(ids, z['ids'])
              and np.array_equal(z['fold'], parent['fold'][ids])
              and np.array_equal(o['fold'], z['fold']), 'order')
        y, contact = o['y'], o['contact']
        source = op.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
        report, per = physical(x, source, ids, fit, z, obj, f2, seen, loc)
        saved = dict(ids=ids, **per)
        labels = sc.cs.classify(loc['masks_active'][:, None], loc['lower_m'], loc['upper_m'])
        h, a = np.where((labels == 0).any(-1))
        check(len(h) == 90, 'local outcomes')
        regions = dict(all=np.ones_like(y), request=np.arange(34) == 0,
                       remote=~o['linked'][:, None],
                       remote_request=(~o['linked'][:, None]) & (np.arange(34) == 0))
        info = json.loads((density/'done.json').read_bytes())
        event = {}
        for arm in op.ARMS:
            laws = []
            for s in SEEDS:
                w, b = sc.cs.sh.read_law(density, info, f'{arm}_{s}', parent['fold'])
                laws.append((w[ids], b[ids]))
            face = parent[arm+'__hit'][ids].any(-1)
            base = parent[arm+'_pair'][ids].astype(bool)
            for mode in op.MODES:
                name = arm+'_'+mode
                gap = sc.sweep(source.point, source.plane, source.action, z[name])
                check(np.isfinite(gap).all(), 'swept gap')
                hit = (gap < -.001) & valid[:, None]
                risk, alert = sc.cs.estimate([hit]*len(SEEDS), ctx['source'], laws,
                                             ctx['fixed'], face)
                if mode == 'forced':
                    check(np.array_equal(alert, base) and all(np.array_equal(
                          hit, parent[f'{arm}_{s}_hit'][ids]) for s in SEEDS), 'M18 sweep')
                top = sc.cs.nomination(hit, ctx['source'].mean(0))
                pick = top[h, a]
                kind = np.where(pick >= 0, labels[h, a, pick], 4)
                event[name] = dict(top=np.bincount(kind, minlength=5).tolist())
                for sub, region in regions.items():
                    event[name][sub] = alarms(alert, base, y, contact, region)
                i, j = np.nonzero(alert != base)
                event[name]['changes'] = np.column_stack([ids[i], j, alert[i, j],
                                                           y[i, j], contact[i, j]]).tolist()
                saved[name+'_pick'] = top
                saved[name+'_alarm'] = alert
                saved[name+'_risk'] = risk
                print(name, event[name]['request'], flush=True)
    sha = save(out, 'cases.npz', **saved)
    seal(out, files={'cases.npz': sha}, training=key, sensor=op.al.c.ir.PINS['fit'],
         labels=[op.al.c.SITE, op.al.CLOCK, AUDIT, F2, OWNER], script=digest(Path(__file__)),
         material=report, alerts=event,
         scope='Development. Counts: dangerous, free, contact. Changes: id, slot, alarm, '
               'danger, contact. Mean support Brier on member sites only. No execution.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
