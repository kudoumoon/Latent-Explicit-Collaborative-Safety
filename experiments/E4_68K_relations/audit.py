"""K3. Blind retention first. Join F3 scoring only to sealed predictions and slots."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68J_evidence import evaluate as e
from experiments.E4_68J_evidence.attribution import changes
from experiments.E4_68J_evidence.proof import OWNERS, strata, flips
from . import memory

J = 'e199808d5ec9647341eed61283c94adbdda191999be0ba0b05cafb4803cf1b8d'
FIELD = '052ed07cafdd5c79f1a883fa5a91f68441a16622e725793f5e48d49972cbe200'


def measure(p, alarm, truth, fixed, active, focus, action, reference):
    y, c = truth['y'], truth['contact']
    (h, k, a), (i, j, b, control), _ = changes(y, action)
    reject, admit = alarm[h, a], ~alarm[k, a]
    pairs = dict(correct=int((reject & admit).sum()), both=int((reject & ~admit).sum()),
                 neither=int((~reject & admit).sum()), reversed=int((~reject & ~admit).sum()))
    correct = (alarm == y).reshape(13, 3, 34).all(1)
    varying = np.ptp(y.astype(int).reshape(13, 3, 34), axis=1) > 0
    e.check(varying.sum() == 45 and varying[:, 0].all(), 'triple denominator')
    cmp = e.score.comparisons(action, y, c, p)
    return dict(**e.warnings(alarm, y, c), brier=float(np.mean((p-y)**2)),
                static_miss=int((fixed & ~alarm).sum()), both_miss=int((fixed & active & ~alarm).sum()),
                dynamic_miss=int((~fixed & active & ~alarm).sum()), gap_alert=int((focus & alarm).sum()),
                change_correct=int(correct[varying].sum()), same_correct=int(correct[~varying].sum()),
                marked_by_guard=int((alarm & (p < .5)).sum()), pair90=pairs,
                original=dict(**e.warnings(alarm[:, 0], y[:, 0], c[:, 0]), triples=int(correct[:, 0].sum())),
                order={k:cmp[k] for k in ('alt','swap','did')},
                delta62=[float(v.mean()) for v in [p[i, b]-p[j, b], p[i, control]-p[j, control]]],
                vs_I8=e.transitions(alarm, reference, y, c))


def table_score(p, fixed, active):
    row = fixed.astype(int)+2*active.astype(int)
    nll = -np.log(np.take_along_axis(p, row[..., None], -1)[..., 0])
    return dict(nll=float(nll.mean()), p11_brier=float(np.mean((p[..., 3]-(fixed & active))**2)),
                parents=nll.reshape(13, -1).mean(1).tolist())


def check_law(pred):
    p = pred['linked_table']
    f = pred['fixed']
    a = pred['linked_active']
    e.check(np.allclose(p[..., 1]+p[..., 3], f, atol=1.e-10, rtol=0.) and
            np.allclose(p[..., 2]+p[..., 3], a, atol=1.e-10, rtol=0.) and
            np.allclose(f, f[:, ::3].repeat(3, 1), atol=1.e-10, rtol=0.) and
            np.allclose(1.-p[..., 0], pred['linked'], atol=1.e-10, rtol=0.) and
            (pred['linked']+1.e-10 >= np.maximum(f,a)).all() and
            (pred['linked'] <= f+a+1.e-10).all(), 'margin conservation')
    return float(np.max(abs(p[..., 1]+p[..., 3]-f)))


def main(out, prep, target, mapped, h5, owners, chain, field, fit):
    meta = json.loads((fit/'done.json').read_bytes())
    e.check(e.digest(field/'done.json') == meta['fields'] == FIELD and
            e.digest(prep/'public.npz') == meta['public'] == e.PUBLIC and
            e.digest(mapped/'learned.npz') == e.G4 and e.digest(chain/'private.npz') == J,
            'receipts')
    for name, pin in meta['files'].items():
        e.check(e.digest(fit/name) == pin, name)
    bank, selections, saved = {}, {}, {}
    action, guard = e.geometry(prep/'public.npz')
    offsets, base, hit = e.frozen(h5)
    meta_g = json.loads((mapped/'done.json').read_bytes())
    g4 = e.forecasts(mapped, meta_g['files'], 'learned', offsets, guard)
    with np.load(fit/'pred.npz') as rows:
        pred = dict(rows)
    err = check_law(pred)
    with np.load(prep/'public.npz') as public:
        for name, path in [('G4', mapped/'learned.npz'), ('K', fit/'proposal.npz')]:
            with np.load(path) as z:
                selections[name] = memory.plan(z['site'], public)
            saved.update({name+'_'+k:v for k, v in selections[name].items()})
    sha = e.save(out, 'locations.npz', **saved)
    with np.load(chain/'private.npz') as z:
        for name in ('J3', 'frozen', 'chain', 'chain_geo', 'chain_sever', 'chain_mean'):
            bank['J_'+name] = (z[name+'__paid'], z[name+'__guard'])
    seeds = [*map(str, e.SEEDS), 'mean']
    bank['I8'] = tuple(np.stack([g4[k][1]['paid'][i] for k in seeds]) for i in (0, 1))
    floor = np.stack([g4[k][1]['native'][1] for k in seeds]) & guard

    def aggregate(x):
        return np.concatenate([x, x.mean(0, keepdims=True)])

    for k, v in pred.items():
        if v.shape != (3, 39, 34) or k.endswith(('_active', '_eta')) or k == 'fixed':
            continue
        x = aggregate(v)
        prior = k if k in meta['modes'] else 'linked'
        own = (aggregate(pred[prior+'_pre']) >= .5) & guard
        bank[k] = (x, x >= .5)
        if not k.endswith('_pre'):
            bank[k+'_guard'] = (x, (x >= .5) | floor | own)
    e.check(not ((aggregate(pred['fixed']) >= .5) & ~bank['linked'][1]).any(),
            'lost fixed source')
    private = {k+'_risk':v[0] for k, v in bank.items()}
    private.update({k+'_alarm':v[1] for k, v in bank.items()})
    phash = e.save(out, 'alarms.npz', **private)
    e.check(e.digest(target) == e.TARGET and e.digest(owners/'owners.npz') == OWNERS, 'scoring pins')
    with np.load(target) as t, np.load(owners/'owners.npz') as z:
        fixed, active = (z[k][..., 1] < -.001 for k in ('fixed','active'))
        truth = e.score.labels(t)
        truth['center'] = e.score.labels({k:t[k+'_center' if k in ('source','static','future') else k]
                                          for k in ('y','contact','gap','source','static','future')})['proxy']
    y, contact = truth['y'], truth['contact']
    stable, focus, avail = e.cohorts(truth, base, hit)
    e.check(np.array_equal(fixed, stable) and np.array_equal(fixed | active, y), 'source truth')
    groups = strata(fixed, active, contact)
    report = {}
    for name, (p, warning) in bank.items():
        report[name] = {s:measure(p[i], warning[i], truth, fixed, active, focus, action, bank['I8'][1][i])
                        for i, s in enumerate(seeds)}
    i8 = report['I8']['mean']
    e.check([i8[k] for k in ('missed','false_free','false_contact')] == [159,77,4]
            and i8['original']['missed'] == 3 and i8['original']['false_free'] == 6 and
            report['J_chain']['mean']['missed'] == 151 and report['J_chain']['mean']['false_free'] == 111,
            'frozen decision replay')
    final = bank['linked_guard'][1][-1]
    retention = {key:memory.evaluate(plan, truth, final if key == 'K' else bank['I8'][1][-1])
                 for key, plan in selections.items()}
    rank = {k:e.score.rank(truth['proxy'].reshape(39, 34, -1), x['direct']) for k,x in selections.items()}
    crosses = {key:{arm:e.score.coverage(r[avail], bank[arm][1][-1][avail])
                    for arm in ('I8','linked_guard')} for key, r in rank.items()}
    removed = int((avail & (rank['K'] == 0) & (rank['G4'] > 0)).sum())
    added = int((avail & (rank['K'] > 0) & (rank['G4'] == 0)).sum())
    shift = {k:flips(final, bank[k][1][-1], groups) for k in
             ('I8','linked_pre','independent_guard','max_guard','constant_guard','geo_guard',
              'roll_guard','frozen_guard','edit_sever_guard','edit_sibling_guard')}
    scores = {}
    for name in ('linked','independent','constant'):
        # Reconstruct P11 per seed from the stored margins and union.
        f, a = pred['fixed'], pred['linked_active']
        union = pred[name]
        tab = np.stack([1-union, union-a, union-f, f+a-union], -1).mean(0)
        scores[name] = table_score(tab, fixed, active)
    with np.load(field/'feedback.npz') as b, np.load(field/'public.npz') as u:
        old = u['center']
        after = old.copy()
        after[..., :2] &= ~b['drop']
        e.check(np.array_equal(after, pred['retained'][0]) and
                (pred['retained'] == after[None]).all(), 'unrelated withdrawal')
        feedback = dict(dropped=int(b['drop'].sum()), retained=int(after.sum()),
                        affected=int(b['drop'].any((-1,-2,-3)).sum()),
                        kept_another=int((b['drop'].any((-1,-2,-3)) & after.any((-1,-2,-3))).sum()),
                        marginal_fixed_error=err)
    private_truth = e.save(out, 'truth.npz', fixed=fixed, active=active, contact=contact, focus=focus,
                           rank_k=rank['K'], rank_g4=rank['G4'], avail=avail, support=guard)
    e.seal(out, scores=report, retention=retention, crosses=crosses, active_gain=[added, removed],
           feedback=feedback, vs=shift, dependence=scores, alarms=phash, locations=sha, truth=private_truth,
           public=e.PUBLIC, target=e.TARGET, fields=FIELD, j=J, h5=e.UPDATE, g4=e.G4,
           fit=e.digest(fit/'done.json'), extra_depth=66924)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
