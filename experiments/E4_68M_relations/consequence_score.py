"""M33. OUT FIT DATA REFERENCE DENSITY SITE OWNER MODEL. Offline replay only."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch

from . import consequence as c, segment_history as sh, event_score as ev, transfer
from .binding_swap import classify, material_exchange
from .leverage import check, digest, load, pinned, seal, OWNER, SEEDS
from .signature_targets import save


def identities(out, train, z, ids, fold):
    key = pinned(out, train)
    meta = json.loads((train/'done.json').read_bytes())
    check(meta['fit'] == c.ir.PINS['fit'] and meta['site'] == c.SITE
          and meta['script'] == digest(Path(c.__file__)) and meta['arms'] == list(c.ARMS),
          'model version')
    for name, pin in meta['files'].items():
        check(digest(train/name) == pin, 'training file '+name)
    for k in range(4):
        with np.load(train/f'weights_{k}.npz') as w:
            check(np.array_equal(w['tr'], np.flatnonzero(fold[:39] != k))
                  and np.array_equal(w['test'], np.flatnonzero(fold == k)), 'training rows')
    check(np.array_equal(z['ids'], ids) and np.array_equal(z['fold'], fold), 'inference alignment')
    return key


def action_gap(p, height, a, velocity):
    check(p.shape == velocity.shape and p.shape[:2] == height.shape, 'velocity grid')
    rows = []
    for i in range(len(p)):
        fields = (p[i], height[i], np.broadcast_to(a[i], (len(p[i]), *a[i].shape)).copy(),
                  velocity[i])
        rows.append(c.swept(*(torch.from_numpy(v) for v in fields)).numpy().T)
    return np.stack(rows)


def estimate(hit, source, law, fixed, face):
    """Supports may differ by seed in the original model."""
    probs = []
    for bits, prior, (w, b) in zip(hit, source, law, strict=True):
        peak = np.max(prior[:, None]*bits, -1)
        probs.append(expit(peak.astype(float)*w[:, None]+b[:, None]).astype(np.float32))
    point = np.stack(probs).astype(float)
    risk = (fixed[None]+(1.-fixed[None])*point).mean(0)
    return risk, (risk >= .5) | face


def nomination(hit, prior):
    check(hit.dtype == bool and prior.shape == hit.shape[::2] and np.isfinite(prior).all(),
          'nomination')
    score = np.where(hit, prior[:, None], -np.inf)
    return np.where(hit.any(-1), score.argmax(-1), -1)


def predict(out, data, z, ref, train, density):
    ids, x = c.ir.public_inputs(data)
    fold, valid = ref['fold'][ids], ref['valid_site'][ids]
    fit_key = identities(out, train, z, ids, fold)
    check(np.array_equal(np.flatnonzero(ref['eligible']), ids), 'eligibility')
    dkey = pinned(out, density)
    check(dkey == transfer.PINS['density'], 'calibration receipt')
    info = json.loads((density/'done.json').read_bytes())
    sub = {k: v[ids] for k, v in x.items()}
    _, p, height, _, a, measured = c.layout(sub)
    check(not (valid & ~measured).any() and valid.any(-1).all(), 'valid sites')
    source = np.stack([ref[f'source_{s}'][ids] for s in SEEDS])
    fixed = ref['fixed_prob'][ids]
    laws, faces, drift = {}, {}, {}
    arrays = dict(ids=ids, fold=fold, valid=valid, prior=source.mean(0), action=a)
    for arm in ('hy', 'geometry'):
        law = []
        for s in SEEDS:
            w, b = sh.read_law(density, info, f'{arm}_{s}', ref['fold'])
            law.append((w[ids], b[ids]))
        face = ref[arm+'__hit'][ids].any(-1)
        hits = [ref[f'{arm}_{s}_hit'][ids] for s in SEEDS]
        risk, alarm = estimate(hits, source, law, fixed, face)
        drift[arm] = float(np.abs(risk-ref[arm+'_risk'][ids]).max())
        check(drift[arm] < 1.e-6 and np.array_equal(alarm, ref[arm+'_pair'][ids]),
              'M18 replay '+arm)
        arrays['m18_'+arm] = alarm
        arrays['m18_'+arm+'_risk'] = risk
        check(all(np.array_equal(u, hits[0]) for u in hits), 'seed-specific motion')
        arrays['m18_'+arm+'_pick'] = nomination(hits[0], arrays['prior'])
        changes = ref[f'{arm}_6801_delta'][ids[:39]].astype(float)
        from .material_model import clearance
        point = p[:39]
        # Restore off-plane position for the M18 piecewise path.
        plane = np.stack([c.ray.motion_basis(row) for row in a[:39]])
        xyz = c.ray.estimate(dict({k: v[:39] for k, v in sub.items()}, valid=sub['z'][:39] > 0)).point
        gap = clearance(*(torch.from_numpy(v) for v in
                          [xyz, changes, plane @ plane.transpose(0, 2, 1), a[:39]])).numpy()
        check(point.shape == xyz.shape and np.array_equal((gap < -.001) & valid[:39, None],
                                                         hits[0][:39]), 'piecewise sweep '+arm)
        arrays['m18_'+arm+'_gap'] = gap
        laws[arm], faces[arm] = law, face
    context = dict(source=source, fixed=fixed, laws=laws, faces=faces)
    for arm in ('static', *c.ARMS):
        v = np.zeros_like(p) if arm == 'static' else z[arm]
        gap = action_gap(p, height, a, v)
        hit = (gap < -.001) & valid[:, None]
        arrays[arm+'_gap'] = gap[:39]
        arrays[arm+'_pick'] = nomination(hit, arrays['prior'])
        for shared, law in laws.items():
            name = shared+'_'+arm
            risk, alarm = estimate([hit]*len(SEEDS), source, law, fixed, faces[shared])
            arrays[name], arrays[name+'_risk'] = alarm, risk
    check(all(np.isfinite(x).all() for x in arrays.values()), 'nonfinite replay')
    return arrays, context, fit_key, dkey, drift


def discriminative(gap, label):
    pos, neg = label == 0, label == 1
    h, a = np.where(pos.any(-1) & neg.any(-1))
    auc = []
    for i, j in zip(h, a):
        d = gap[i, j, pos[i, j], None]-gap[i, j, neg[i, j]][None, :]
        auc.append(((d < 0)+.5*(d == 0)).mean())
    return h, a, np.array(auc)


def paired_directions(action, label, gap):
    wins = ties = n = 0
    for i, moves in enumerate(action):
        for j, k in material_exchange.score.equal_alt(moves):
            for a, b in ((j, k), (k, j)):
                use = (label[i, a] == 0) & (label[i, b] == 1)
                diff = gap[i, a, use]-gap[i, b, use]
                n += len(diff)
                wins += int((diff < 0).sum())
                ties += int((diff == 0).sum())
    return dict(n=n, wins=wins, ties=ties)


def locate(arrays, site):
    mask, lo, hi = (site[k] for k in ('masks_active', 'lower_m', 'upper_m'))
    labels = classify(mask[:, None], lo, hi)
    group = site['component']
    check(mask.sum() == 4065 and [(labels == j).sum() for j in range(3)] == [4702, 133137, 371],
          'material labels')
    summary = {}
    h, a = np.where((labels == 0).any(-1))
    for arm in ['static', 'm18_geometry', 'm18_hy', *c.ARMS]:
        gap = arrays[arm+'_gap']
        r, j, auc = discriminative(gap, labels)
        vec = [float(auc[group[r] == g].mean()) if (group[r] == g).any() else None
               for g in np.unique(group)]
        check(len(r) == 84, 'paired actions')
        pick = arrays[arm+'_pick'][:39]
        chosen = pick[h, a]
        kind = np.where(chosen >= 0, labels[h, a, chosen], 4)
        err = np.maximum(0., np.maximum(lo-gap, gap-hi))
        coverage = np.isfinite(lo)
        estimate = gap < -.001
        summary[arm] = dict(actions=len(r), auc=float(auc.mean()), by_component=vec,
                            macro=float(np.mean([v for v in vec if v is not None])),
                            mean_error_mm=1000*float(err[coverage].mean()), eligible=len(h),
                            nomination=np.bincount(kind, minlength=5).tolist(),
                            no_nomination_all=int((pick < 0).sum()),
                            positive_hit=int((estimate & (labels == 0)).sum()),
                            negative_hit=int((estimate & (labels == 1)).sum()),
                            equal_actions=paired_directions(arrays['action'][:39], labels, gap))
    return summary, labels


def exchange(arrays, context, site, labels):
    h, a, k, b = site['swap'].T
    acts = arrays['action']
    check(np.array_equal(a, b) and (h//3 == k//3).all() and np.array_equal(acts[h], acts[k])
          and np.array_equal(arrays['fold'][h], arrays['fold'][k]), 'swap rows')
    free = (site['code'] == 0) & ~site['contact']
    alt = np.array([material_exchange.alternative(acts[i], free[i] & free[j], d)
                    for i, d, j, _ in site['swap']])
    results = {}
    for arm in ('static', *c.ARMS):
        entries = {}
        gap = arrays[arm+'_gap']
        for name, mask in [('penetrating', labels[h, a] == 0), ('separated', labels[h, a] == 1),
                           ('all', np.ones_like(labels[h, a], bool))]:
            changes = {}
            for mode, action in [('original_pair', a), ('free_control', alt)]:
                for side, x, y in [('dangerous_history', h, k), ('legal_history', k, h)]:
                    use = action >= 0
                    u, v, act = x[use], y[use], action[use]
                    bits = (gap[u, act] < -.001) & arrays['valid'][u]
                    donor = (gap[v, act] < -.001) & arrays['valid'][u]
                    new = np.where(mask[use], donor, bits)
                    src = context['source'][:, u]
                    law = [(w[u], b[u]) for w, b in context['laws']['hy']]
                    face = context['faces']['hy'][u, act, None]
                    risk, alarm = estimate([new[:, None]]*len(SEEDS), src, law,
                                           context['fixed'][u, act, None], face)
                    old = arrays['hy_'+arm][u, act]
                    before = arrays['hy_'+arm+'_risk'][u, act]
                    changes[mode+'_'+side] = dict(
                        rows=len(u), support=int(mask[use].any(-1).sum()),
                        sites=int(mask[use].sum()), removed=int((bits & ~new).sum()),
                        added=int((new & ~bits).sum()), lost=int((old & ~alarm[:, 0]).sum()),
                        gained=int((~old & alarm[:, 0]).sum()),
                        risk_drop=float(np.mean(before-risk[:, 0])),
                        per_case=np.stack([before, risk[:, 0], old, alarm[:, 0]], 1).tolist())
            entries[name] = changes
        results[arm] = entries
    return results


def evaluate(arrays, o, model):
    ids, fold, linked = o['ids'], o['fold'], o['linked']
    check(np.array_equal(ids, arrays['ids']) and np.array_equal(ids, model['ids'])
          and np.array_equal(fold, arrays['fold']) and (~linked).sum() == 89
          and all(len(np.unique(fold[o['component'] == g])) == 1 for g in np.unique(o['component'])),
          'group boundary')
    labels = dict(danger=o['y'], contact=o['contact'], free=~(o['y'] | o['contact']))
    alarms = {k[:-5]: arrays[k[:-5]] for k in arrays if k.endswith('_risk')}
    alarms.update({'m23_'+k: model[k].astype(bool) for k in ('hy', 'geometry')})
    summary = {}
    orig = np.arange(34) == 0
    for panel, keep in {'f3': ids < 39, 'remote': ~linked, 'all': ids >= 0,
                        **{'fold'+str(k): fold == k for k in range(4)}}.items():
        row = {}
        for part, cols in [('all', np.ones(34, bool)), ('original', orig), ('extended', ~orig)]:
            use = keep[:, None] & cols
            base = alarms['m23_hy']
            row[part] = dict(population=ev.counts(use, labels), methods={
                name: dict(**ev.alarms(pred, use, labels),
                           added=ev.counts(use & pred & ~base, labels),
                           removed=ev.counts(use & ~pred & base, labels),
                           changed=ids[use[:, 0] & (pred[:, 0] != base[:, 0])].tolist())
                for name, pred in alarms.items()})
        summary[panel] = row
    return summary


def main(out, train, data, reference, density, site, owner, model):
    torch.set_num_threads(3)
    with np.load(train/'cases.npz') as z, load(out, reference, c.ir.PINS['fit']) as ref:
        arrays, context, fit_key, dkey, drift = predict(out, data, z, ref, train, density)
    for key in ('z', 'pose', 'rgb', 'action', 'k'):
        with np.load(data/'public.npz') as x:
            rows = x[key][:39]
        if key in ('z', 'pose', 'rgb'):
            rows = rows[:, 48]
        check(np.array_equal(rows, rows[::3].repeat(3, 0)), 'terminal '+key)
    result = save(out, 'cases.npz', **arrays)
    check(pinned(out, site) == c.SITE and digest(site/'sites.npz') ==
          json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'site receipt')
    with np.load(site/'sites.npz') as z:
        check(np.array_equal(arrays['fold'][:39], z['fold']), 'site folds')
        location, labels = locate(arrays, z)
        swaps = exchange(arrays, context, z, labels)
    with load(out, owner, OWNER) as o, load(out, model, c.ir.PINS['model']) as m:
        panels = evaluate(arrays, o, m)
    seal(out, script=digest(Path(__file__)), files={'cases.npz': result}, training=fit_key,
         site=c.SITE, density=dkey, transfer=c.ir.PINS['fit'], owner=OWNER,
         model=c.ir.PINS['model'], replay=drift, locations=location, exchanges=swaps, panels=panels,
         scope='OOF alerts only. M18 laws frozen. Nomination among predicted hits by mean identity. '
               'Bins: penetrating, separated, ambiguous, other, absent. Swaps in original M8c order, '
               'then M32 free subset. Columns before, after, alarm before, alarm after.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
