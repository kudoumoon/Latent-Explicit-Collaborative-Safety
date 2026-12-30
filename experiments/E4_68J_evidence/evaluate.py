"""E4.68-J. Score sealed F3-train predictions. No fitting or execution.

python -m experiments.E4_68J_evidence.evaluate OUT PREP TARGET G4 H5 FIT
Only done.json is public. Every warning and nomination precedes the label join.
"""
import json
from pathlib import Path
import re
import sys

import numpy as np

from experiments.E4_68F_relations import relook as rays, score
from experiments.E4_68F_relations.score import check
from experiments.E4_68G_relations.feedback import digest, seal
from experiments.E4_68I_convergence.bind import UPDATE, save
from experiments.E4_68I_convergence.review import G4, PRED, PUBLIC, TARGET, warnings

SEEDS = [6801, 6802, 6803]
STAGES = ('native', 'center', 'paid')


def protection(z, directions, actions):
    """I7 centre support in the camera frame. No height or object identities."""
    stable = (z > 0).all(0) & (np.ptp(z, axis=0) <= .001)
    distance = rays.swept_distance(z[-1, :, None] * directions, actions)
    return (stable & (distance < .199)).any(1)


def geometry(public):
    with np.load(public) as data:
        action, k = data['action'], data['k']
        z = data['z'][:, rays.FRAMES].reshape(39, 3, -1).astype(float)
        check(np.allclose(data['pose'][:, rays.FRAMES], np.eye(4), rtol=0., atol=1.e-9)
              and np.array_equal(z > 0, data['valid'][:, rays.FRAMES].reshape(z.shape))
              and np.array_equal(action, action[::3].repeat(3, 0))
              and all(len(score.equal_alt(a)) == 16 for a in action[::3]), 'F3 registration')
    y, x = np.divmod(np.arange(rays.PATCHES), 52)
    support = np.stack([protection(depth, rays.rays(12*x+6, 12*y+6, intr, np.eye(3)), end)
                        for depth, intr, end in zip(z, k, action, strict=True)])
    return action, support


def motion(features, fits):
    """Replay the separately fitted centre model and the full paid model."""
    c, p = features['center'], features['measured']
    result = {}
    for name, stage in (('free', 'center'), ('full', 'paid')):
        seen = set()
        change = np.empty(c.shape[:2], float)
        for row in fits:
            if row['name'] != name:
                continue
            fold = row['fold']
            check(fold in range(4) and fold not in seen
                  and row['test'] == [g for g in range(13) if g % 4 == fold]
                  and row['train'] == [g for g in range(13) if g % 4 != fold], 'H5 split')
            seen.add(fold)
            ids = np.arange(len(c))//3 % 4 == fold
            beta = np.array(row['coefficients'], float)
            change[ids] = c[ids] @ beta[:8]
            if name == 'full':
                change[ids] += p[ids] @ beta[8:]
        check(len(seen) == 4 and np.isfinite(change).all(), 'H5 coverage')
        result[stage] = change
    return result


def update(p, delta):
    """Preserve exact zero changes and saturated probabilities without clipping."""
    q = p.astype(float)
    use = (q > 0) & (q < 1) & (delta != 0)
    logit = np.log(q[use]) - np.log1p(-q[use]) + delta[use]
    q[use] = np.exp(-np.logaddexp(0., -logit))
    return q


def policies(p, changes, support):
    result = {'native': (p, p >= .5)}
    for stage in ('center', 'paid'):
        q = update(p, changes[stage])
        result[stage] = (q, (q >= .5) | ((p >= .5) & support))
    return result


def frozen(update_dir):
    check(digest(update_dir/'done.json') == UPDATE, 'H5 receipt')
    meta = json.loads((update_dir/'done.json').read_bytes())
    check(digest(update_dir/'features.npz') == meta['features']
          and digest(update_dir/'fits.json') == meta['fits']
          and digest(update_dir/'pred.npz') == meta['predictions'] == PRED, 'H5 files')
    with np.load(update_dir/'features.npz') as data:
        changes = motion(data, json.loads((update_dir/'fits.json').read_bytes()))
        # H5 fit.binary concatenates the two half-interval hits first, over four tickets.
        hit = data['bits'][..., :2].any(-1)
    with np.load(update_dir/'pred.npz') as data:
        base = {key: data[key] for key in ('g4', 'free', 'measured', 'static')}
    for stage, name in [('center', 'free'), ('paid', 'measured')]:
        check(np.allclose(update(base['g4'], changes[stage]), base[name], rtol=0., atol=1.e-11),
              'H5 replay')
    return changes, base, hit


def read(path, pin):
    check(digest(path) == pin, 'model prediction hash')
    with np.load(path) as data:
        p, site = data['risk'], data['site']
    check(p.shape == score.SHAPE and site.shape == (*score.SHAPE, 5, *score.GRID)
          and p.dtype.kind == site.dtype.kind == 'f' and np.isfinite(site).all()
          and ((p >= 0) & (p <= 1)).all(), 'prediction format')
    return p, site


def forecasts(folder, files, mode, changes, support):
    """Check mean probabilities and mean site scores before top-four selection."""
    result = {}
    for seed in [*SEEDS, 'mean']:
        name = (mode if seed == 'mean' else f'{mode}_{seed}') + '.npz'
        p, site = read(folder/name, files[name])
        if seed == SEEDS[0]:
            ps, ss = p.astype(float), site.astype(float)
        elif seed == 'mean':
            check(np.array_equal((ps/3).astype(p.dtype), p)
                  and np.array_equal((ss/3).astype(site.dtype), site), 'ensemble average')
        else:
            ps += p
            ss += site
        result[str(seed)] = (score.top_four(site), policies(p.astype(float), changes, support))
    return result


def cohorts(truth, base, hit):
    y = truth['y']
    stable = y.reshape(13, 3, 34).all(1).repeat(3, 0)
    boundary = stable & (truth['kind'] == 0) & (base['static'] < .5) & ~hit
    focus = boundary & (base['measured'] < .5)
    active = (truth['kind'] == 1) & truth['proxy'].any((-2, -1))
    check([int(m.sum()) for m in (y, truth['contact'], stable, boundary, focus, active)]
          == [345, 4, 291, 146, 143, 78] and not focus[:, 0].any()
          and all(np.array_equal(focus, boundary & (base[key] < .5)) for key in ('free', 'g4')),
          'I frozen cohorts')
    return stable, focus, active


def transitions(pred, ref, y, contact):
    """Within-budget comparison with matching G4 seed. Signs refer to errors added."""
    added, removed = pred & ~ref, ref & ~pred
    free = ~(y | contact)
    result = dict(recovered=int((added & y).sum()), lost=int((removed & y).sum()),
                  added_free=int((added & free).sum()), cleared_free=int((removed & free).sum()),
                  added_contact=int((added & contact).sum()),
                  cleared_contact=int((removed & contact).sum()))
    diff = pred.astype(int) - ref.astype(int)
    for name, values in [('missed', -diff*y), ('false_free', diff*free),
                         ('false_contact', diff*contact)]:
        count = values.reshape(-1, 3, y.shape[1]).sum((1, 2))
        result[name] = dict(net=int(count.sum()), better=int((count < 0).sum()),
                            worse=int((count > 0).sum()), parents=count.tolist())
    return result


def original(p, alarm, y, contact, rank):
    p, alarm, y, contact, rank = (x[:, 0] for x in (p, alarm, y, contact, rank))
    check((y.reshape(13, 3).sum(1) == 1).all() and not contact.any(), 'original histories')
    bad = p[y].repeat(2)
    safe = p[~y]
    return dict(**warnings(alarm, y, contact), brier=float(np.mean((p-y)**2)),
                swap=score.ordering(bad-safe), free_pair_abs=float(np.abs(
                    np.diff(safe.reshape(-1, 2), axis=1)).mean()),
                **score.coverage(rank[y], alarm[y]))


def summarize(p, alarm, ref, rank, action, truth, groups):
    y, contact = truth['y'], truth['contact']
    stable, focus, active = groups
    comparisons = score.comparisons(action, y, contact, p)
    check([comparisons[key]['n'] for key in ('alt', 'swap', 'did')] == [208, 90, 62],
          'F3 pair roster')
    return dict(**warnings(alarm, y, contact), brier=float(np.mean((p-y)**2)),
                stable_miss=int((~alarm & stable).sum()),
                dynamic_miss=int((~alarm & y & ~stable).sum()),
                common_alerts=int((alarm & focus).sum()),
                protected=int((alarm & (p < .5)).sum()),
                active=score.coverage(rank[active], alarm[active]),
                original=original(p, alarm, y, contact, rank),
                alt=comparisons['alt'], swap=comparisons['swap'], did=comparisons['did'],
                logit_did=comparisons['logit']['did'],
                vs_g4=transitions(alarm, ref, y, contact))


def validate(rows, base, truth):
    for stage, expected in [('native', (175, 80, 4, 150, 25)),
                            ('center', (161, 74, 4, 151, 10)),
                            ('paid', (159, 77, 4, 151, 8))]:
        r = rows[stage]
        check(tuple(r[k] for k in ('missed', 'false_free', 'false_contact',
                                    'stable_miss', 'dynamic_miss')) == expected, 'I replay')
    check(rows['native']['active']['hit4'] == 40 and rows['native']['active']['joint4'] == 27
          and rows['paid']['original']['missed'] == 3, 'G4 sources and I originals')
    unprotected = {k: warnings(base[k] >= .5, truth['y'], truth['contact'])
                   for k in ('free', 'measured')}
    check([v['missed'] for v in unprotected.values()] == [166, 164], 'H5 replay')
    return unprotected


def main(out, prep, target, mapped, h5, fit):
    public = prep/'public.npz'
    check(digest(public) == PUBLIC and digest(mapped/'learned.npz') == G4, 'public or G4')
    action, support = geometry(public)
    changes, base, hit = frozen(h5)
    g = json.loads((mapped/'done.json').read_bytes())
    meta = json.loads((fit/'done.json').read_bytes())
    modes = meta['modes']
    for field in ('public', 'target', 'capture', 'transport', 'replies', 'index'):
        if field in meta:
            check(meta[field] == g[field], 'crossed model inputs')
    check(g['seeds'] == meta['seeds'] == SEEDS and modes and len(set(modes)) == len(modes)
          and all(re.fullmatch(r'[A-Za-z0-9_-]+', m) and m != 'g4' for m in modes), 'model roster')
    preds = {'g4': forecasts(mapped, g['files'], 'learned', changes, support)}
    check(np.array_equal(preds['g4']['mean'][1]['native'][0], base['g4']), 'G4 alignment')
    for mode in modes:
        preds[mode] = forecasts(fit, meta['files'], mode, changes, support)

    check(digest(target) == TARGET, 'scoring file')
    with np.load(target) as t:
        truth = score.labels(t)
    groups = cohorts(truth, base, hit)
    proxy = truth['proxy'].reshape(*score.SHAPE, -1)
    private = dict(y=truth['y'], contact=truth['contact'], kind=truth['kind'], action=action,
                   stable=groups[0], focus=groups[1], active=groups[2], support=support,
                   center_change=changes['center'], paid_change=changes['paid'])
    results = {}
    for mode, variants in preds.items():
        results[mode] = {}
        for seed, (ids, arms) in variants.items():
            key = mode+'__'+seed
            rank = score.rank(proxy, ids)
            private[key+'_ids'], private[key+'_rank'] = ids, rank
            rows = {}
            for stage, (p, alarm) in arms.items():
                ref = preds['g4'][seed][1][stage][1]
                rows[stage] = summarize(p, alarm, ref, rank, action, truth, groups)
                private[key+'_'+stage+'_risk'] = p
                private[key+'_'+stage+'_alarm'] = alarm
            results[mode][seed] = rows
    h5_only = validate(results['g4']['mean'], base, truth)
    joint_vs = {}
    if 'joint' in preds:
        trial = preds['joint']['mean'][1]
        for mode in modes:
            if mode != 'joint':
                ref = preds[mode]['mean'][1]
                joint_vs[mode] = {stage: transitions(trial[stage][1], ref[stage][1],
                                                     truth['y'], truth['contact'])
                                  for stage in STAGES}
    pin = save(out, 'private.npz', **private)
    seal(out, public=PUBLIC, target=TARGET, g4=G4, h5=UPDATE, fit=digest(fit/'done.json'),
         mapped=digest(mapped/'done.json'), script=digest(Path(__file__)), private=pin,
         modes=modes, seeds=SEEDS, threshold=.5, h5_unprotected=h5_only, results=results,
         joint_vs=joint_vs,
         counts=dict(n=1326, danger=345, free=977, contact=4, original_danger=13,
                     original_free=26, stable=291, dynamic=54, active=78, common=143),
         extra_depth=dict(native=0, center=0, paid=66924),
         scope='F3 train OOF, candidate warnings only. I protection changes alarms only. '
               'Brier and rankings use continuous probabilities before protection. '
               'Mean probability precedes H5. Parent deltas count excess errors vs each named reference.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
