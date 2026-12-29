"""C25. Independent reviews of already chosen C5 movements, one length per reply."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C24_reader import controlled as c24
from wms.safemove import require
from . import bank

d, old = c24.d, c24.old
C24 = '7ea971d5802eb504d4c8ffbb48693fb63d36013239fac7a45b2dbf43f5471a78'
MODELS = ('early', 'late', 'geo', 'roll')
SHAPE = (d.N, 2, 3)


def predictions(folder, pin, *, cache=None):
    meta = old.check(folder, pin)
    prior = cache is None
    if not prior:
        require(meta['cache'] == cache and meta['panel'] == 'c5', 'C25 model provenance')
    modes = ('H', 'geo', 'local', 'roll') if prior else MODELS
    axes = dict(risk=(), chance=(9,), conditional=(9, 9))
    if not prior:
        axes['after'] = (9,)
    keys = [m+'_'+k for m in modes for k in axes]
    x = old._npz(folder/'predictions.npz', meta['predictions'], keys)
    models = {}
    for m in modes:
        row = {k: x[m+'_'+k] for k in axes}
        for k, v in row.items():
            require(v.shape == SHAPE+axes[k] and ((0 <= v) & (v <= 1)).all(),
                    'invalid probability '+m+'_'+k)
        models['C24_'+m if prior else m] = row
    return models


def simple(a):
    """C16-F ranking adapted to one length. Equal support resolves by RGB, radius, ID."""
    low = a['low'].swapaxes(-1, -2).astype(float)
    rgb = a['RGB'][:, :, None, :]
    require(np.isfinite(rgb).all() and np.isfinite(low).all() and (low >= 0).all(),
            'invalid C16 features')

    def score(*signals):
        keys = np.broadcast_arrays(a['ids'][:, :, None, :], d.DX**2+d.DY**2, *signals)
        order = np.lexsort(keys, axis=-1)
        return 9.-order.argsort(-1)

    return dict(fixed=score(np.zeros_like(low)), geometry=score(-low),
                C16_RGB=score(-rgb, -low))


def retain(first, conditional=None):
    """Four temporary indices per movement. Greedy minimum over single-miss contexts."""
    keep = np.zeros_like(first, bool)
    value = first
    for step in range(4):
        choice = np.where(keep, -np.inf, value).argmax(-1)
        np.put_along_axis(keep, choice[..., None], True, axis=-1)
        if conditional is not None and step < 3:
            update = np.take_along_axis(conditional, choice[..., None, None], -2)[..., 0, :]
            value = update if step == 0 else np.minimum(value, update)
    return keep


def schedule(first, conditional=None, keep=None, center=False):
    """Seal both choices under a checked miss. The second is never bought on a hit."""
    if keep is None:
        keep = np.ones_like(first, bool)
    require(first.shape == keep.shape and first.shape[-1] == 9 and keep.dtype == bool
            and (keep.sum(-1) >= 2).all() and np.isfinite(first).all(), 'site scores')
    pos = np.where(keep, first, -np.inf).argmax(-1)
    if center:
        require(keep[..., 4].all(), 'center absent')
        pos.fill(4)
    second = first
    if conditional is not None:
        require(conditional.shape == first.shape+(9,) and np.isfinite(conditional).all(),
                'conditional site scores')
        second = np.take_along_axis(conditional, pos[..., None, None], -2)[..., 0, :]
    legal = keep & (pos[..., None] != np.arange(9))
    return np.stack([pos, np.where(legal, second, -np.inf).argmax(-1)]), keep


def policies(a, models):
    controls = simple(a)
    plans = {name: schedule(z) for name, z in controls.items()}
    for name, row in models.items():
        z, c = row['chance'], row['conditional']
        plans[name] = schedule(z, c)
        plans[name+'_center'] = schedule(z, c, center=True)
        plans[name+'_center_static'] = schedule(z, center=True)
        if name in ('early', 'late', 'C24_H'):
            plans[name+'_static'] = schedule(z)
            for tag, mask in [('top4', retain(z)), ('complement4', retain(z, c)),
                              ('geometry4', retain(controls['geometry'])),
                              ('fixed4', retain(controls['fixed']))]:
                plans[name+'_'+tag] = schedule(z, c, mask)
            # With two reads, the first two complementary sites are the full search.
            require(np.array_equal(plans[name][0], plans[name+'_complement4'][0]),
                    'complement shortlist changed first or second choice')
    return {name+'_'+key: x for name, values in plans.items()
            for key, x in zip(('plan', 'keep'), values, strict=True)}


def replay(base, plan, keep, query):
    """C5 returns integral strict-point counts. Absence of a reply is a protocol error."""
    require(base.ndim == 3 and base.shape[1:] == (2, 3) and np.isin(base, d.OUTCOMES).all()
            and plan.shape == (2, *base.shape) and plan.dtype.kind == 'i'
            and ((plan >= 0) & (plan < 9)).all() and (plan[0] != plan[1]).all()
            and keep.shape == base.shape+(9,) and keep.dtype == bool
            and np.take_along_axis(keep, np.moveaxis(plan, 0, -1), -1).all(),
            'invalid or unretained request')
    state = base.astype('<U7')
    position = np.full(plan.shape, -1, dtype=np.int16)
    points = np.full_like(position, -1)
    verdict = []
    for step, choices in enumerate(plan):
        i, s, j = active = np.where(state != 'REJECT')
        if len(i):
            pos = choices[active]
            measured = query(i, s, pos, j)
            require(measured.shape == pos.shape and measured.dtype.kind in 'iu'
                    and ((0 <= measured) & (measured <= 1024)).all(), 'C5 physical reply')
            position[step][active] = pos
            points[step][active] = measured
            state[active] = np.where(measured > 0, 'REJECT', state[active])
        verdict.append(state.copy())
    return dict(position=position, points=points, verdict=np.stack(verdict))


def off_policy(row, proof, truth, base, center=False):
    """Matched first misses, including V3 rejects. Each eligible action has unit weight."""
    p, c = row['chance'], row['conditional']
    valid = ~proof
    if center:
        valid = valid & (np.arange(9) == 4)
    legal = ~np.eye(9, dtype=bool)
    static = np.where(legal, p[..., None, :], -np.inf).argmax(-1)
    updated = np.where(legal, c, -np.inf).argmax(-1)
    a = np.take_along_axis(proof, static, -1)
    b = np.take_along_axis(proof, updated, -1)
    danger = truth == 'PENETRATION'
    before = row['risk'][..., None]
    metrics = dict(static=a, updated=b, gain=b & ~a, loss=a & ~b, changed=static != updated,
                   risk_brier_before=(before-danger[..., None])**2)
    if 'after' in row:
        after = row['after']
        metrics.update(risk_brier_after=(after-danger[..., None])**2, up=after > before,
                       down=after < before, tie=after == before)
    n = valid.sum(-1)
    result = {}
    for key, pool in [('all', np.ones_like(danger)), ('danger', danger),
                      ('normal', ~danger), ('reviewable', base != 'REJECT'),
                      ('unsafe_pass', danger & (base == 'PASS'))]:
        used = pool & (n > 0)
        part = dict(pool=int(pool.sum()), actions=int(used.sum()), misses=int(n[used].sum()))
        for name, value in metrics.items():
            part[name] = float(((value*valid).sum(-1)[used]/n[used]).mean()) if used.any() else None
        result[key] = part
    cases = {}
    for name, condition in [('gain', b & ~a), ('loss', a & ~b), ('both_miss', ~(a | b))]:
        mask = valid & condition & danger[..., None]
        cases[name] = None
        if mask.any():
            i, s, j, first = key = tuple(np.argwhere(mask)[0].tolist())
            cases[name] = dict(history=i, side=s, length=old.fb.LENGTH[j], initial=str(base[i, s, j]),
                               first=first, static_second=int(static[key]), static_hit=bool(a[key]),
                               updated_second=int(updated[key]), updated_hit=bool(b[key]),
                               before=float(row['risk'][key[:-1]]),
                               after=float(row['after'][key]) if 'after' in row else None)
    result['examples'] = cases
    return result


def changed_risk(row, receipt, truth):
    """The observed zero-count subset only. Never infer safety from the zero count."""
    measured = receipt['points'][0] == 0
    before = row['risk'][measured]
    pos = receipt['position'][0][measured]
    after = row['after'][(*np.where(measured), pos)]
    labels = truth[measured]
    danger = labels == 'PENETRATION'
    result = {}
    for key, use in [('all', np.ones_like(danger)), ('danger', danger), ('normal', ~danger)]:
        x, y = before[use], after[use]
        result[key] = dict(n=len(x), up=int((y > x).sum()), down=int((y < x).sum()),
                           tie=int((y == x).sum()),
                           before=c24.ev.quality(x, labels[use]) if len(x) else None,
                           after=c24.ev.quality(y, labels[use]) if len(x) else None)
    return result


def witness_quality(row, proof, danger, receipt):
    """P(witness | danger). Selected-site quality and all-site quality are distinct."""
    q = row['chance']

    def quality(pred, actual):
        return dict(n=int(actual.size), hits=int(actual.sum()),
                    mean=float(pred.mean()) if actual.size else None,
                    frequency=float(actual.mean()) if actual.size else None,
                    brier=float(((pred-actual)**2).mean()) if actual.size else None)

    one = q.argmax(-1)
    picked = (*np.where(danger), one[danger])
    used = danger & (receipt['position'][0] >= 0)
    paid = (*np.where(used), receipt['position'][0][used])
    return dict(all_sites=quality(q[danger], proof[danger]),
                first=quality(q[picked], proof[picked]), paid_first=quality(q[paid], proof[paid]))


def comparisons(row, keep, plan, reference, base, truth, proof, risk):
    """Charge one read per issued action-specific request. Offline coverage has no vote."""
    danger = truth == 'PENETRATION'
    missed = danger & (base == 'PASS')
    possible = (proof & keep).any(-1)
    group = np.arange(len(base))//7
    result = dict(indices=int(keep.sum(-1).max()), offline_kept=int((possible & danger).sum()),
                  offline_kept_unsafe_pass=int((possible & missed).sum()))
    hits = np.zeros_like(danger)
    for k, verdict in enumerate(row['verdict']):
        fixed = (verdict == 'REJECT') & missed
        point = row['points'][k]
        reads = int((row['position'][:k+1] >= 0).sum())
        hit = np.take_along_axis(proof, plan[k, ..., None], -1)[..., 0]
        hits |= hit
        result[str(k+1)] = dict(d.counts(truth, base, verdict), reads=reads, pixels=1024*reads,
            step_reads=int((point >= 0).sum()), step_zero=int((point == 0).sum()),
            step_fixed=int(((point > 0) & missed).sum()),
            offline_covered=int((hits & danger).sum()),
            no_alarm_fixed=int((fixed & (risk < .5)).sum()) if risk is not None else None,
            fixed_family=[int(fixed[group//4 == f].sum()) for f in range(6)],
            vs_C24_H=d.paired(truth, verdict, reference['verdict'][k], group))
    return result


def examples(a, truth, event, model, row):
    """Deterministic first cases with trace, including both directions of rank errors."""
    base, risk = a['base'], model['risk']
    danger = truth == 'PENETRATION'
    missed = danger & (base == 'PASS')
    first, final = row['verdict']

    def case(i, s, j):
        item = dict(history=int(i), side=int(s), length=old.fb.LENGTH[j], event=str(event[i]),
                    truth=str(truth[i, s, j]), risk=float(risk[i, s, j]),
                    initial=str(base[i, s, j]), steps=[])
        for k in range(2):
            pos = int(row['position'][k, i, s, j])
            if pos < 0:
                break
            points = int(row['points'][k, i, s, j])
            step = dict(position=pos, tile=int(a['ids'][i, s, pos]), points=points,
                        after=str(row['verdict'][k, i, s, j]))
            if k == 0 and points == 0 and 'after' in model:
                step['risk_after'] = float(model['after'][i, s, j, pos])
            item['steps'].append(step)
        item['final'] = str(final[i, s, j])
        return item

    def example(mask):
        return case(*np.argwhere(mask)[0]) if mask.any() else None

    out = dict(saved=example(missed & (final == 'REJECT')),
               no_alarm_saved=example(missed & (risk < .5) & (final == 'REJECT')),
               late=example(missed & (first == 'PASS') & (final == 'REJECT')),
               remaining=example(missed & (final == 'PASS')),
               harmful=example(~danger & (base == 'PASS') & (final == 'REJECT')),
               contact=example((truth == 'CONTACT') & (final == 'PASS')))
    if 'after' in model:
        zero = row['points'][0] == 0
        ix = np.where(zero)
        lower = np.zeros_like(zero)
        lower[ix] = model['after'][(*ix, row['position'][0][ix])] < risk[ix]
        out.update(harmful_risk_drop=example(danger & lower), helpful_risk_drop=example(~danger & lower))
    axes = dict(same_history=dict(win=None, failure=None), same_action=dict(win=None, failure=None))
    for i, s, j in np.ndindex(danger.shape):
        x = (i, s, j)
        if not danger[x]:
            continue
        static = (i//7)*7
        alternatives = [static] if i != static else range(static+1, static+7)
        for name, candidates in [('same_history', [(i, 1-s, j)]),
                                 ('same_action', [(h, s, j) for h in alternatives])]:
            for y in candidates:
                key = 'win' if risk[x] > risk[y] else 'failure'
                if not danger[y] and axes[name][key] is None:
                    axes[name][key] = [case(*x), case(*y)]
    return dict(**out, **axes)


def constant_center(row, proof, truth, base, fold):
    """Compare miss updates on identical centers. No probability clipping or imputation."""
    q = np.empty(len(fold))
    training = []
    for k in np.unique(fold):
        tr = proof[fold != k]
        n, hits = int(tr.any(-1).sum()), int(tr[..., 4].sum())
        require(n > 0, 'no training proof')
        q[fold == k] = hits/n
        training.append(dict(fold=int(k), n=n, hits=hits, q=hits/n))
    p = row['risk']
    den = 1-p*q[:, None, None]
    after = np.divide(p*(1-q[:, None, None]), den, out=np.full(p.shape, np.nan), where=den > 0)
    danger = truth == 'PENETRATION'
    result = dict(training=training)
    miss = ~proof[..., 4]
    for key, use in [('all', miss), ('danger', miss & danger), ('normal', miss & ~danger),
                     ('reviewable', miss & (base != 'REJECT'))]:
        undefined = use & (den == 0)
        item = dict(n=int(use.sum()), danger=int((use & danger).sum()),
                    undefined=np.argwhere(undefined).tolist())
        for tag, value in [('before', p), ('learned', row['after'][..., 4]), ('constant', after)]:
            valid = use.any() and np.isfinite(value[use]).all()
            item[tag] = float(((value[use]-danger[use])**2).mean()) if valid else None
        result[key] = item
    return result


def report(a, truth, event, models, plans, receipts):
    proof = a['counts'].swapaxes(-1, -2) > 0
    danger = truth == 'PENETRATION'
    base = a['base']
    baseline = d.counts(truth, base, base)
    require([baseline['table'][s+'_PASS'] for s in d.Y] == [28, 568, 44]
            and baseline['table']['PENETRATION_REJECT'] == 368
            and np.array_equal(danger, proof.any(-1)), 'C5 panel or proof drift')
    result = dict(V3=baseline, danger=int(danger.sum()), histories=len(base), lengths=old.fb.LENGTH,
                  layouts=24, families=6, pixels_per_query=1024, risk={}, policies={},
                  counterfactual={}, examples={})
    for name, row in receipts.items():
        source = next((m for m in models if name == m or name.startswith(m+'_')), None)
        risk = models[source]['risk'] if source is not None else None
        result['policies'][name] = comparisons(row, plans[name+'_keep'], plans[name+'_plan'],
                                                receipts['C24_H'], base, truth, proof, risk)
    for name, model in models.items():
        row = receipts[name]
        risk = model['risk']
        quality = dict(quality=c24.ev.quality(risk, truth), paired=c24.ev.pairs(risk, danger))
        counter = dict(all_first_misses=off_policy(model, proof, truth, base),
                       center_misses=off_policy(model, proof, truth, base, center=True))
        if 'after' in model:
            quality.update(q=witness_quality(model, proof, danger, row),
                           after_miss=changed_risk(model, row, truth),
                           center_after_miss=changed_risk(model, receipts[name+'_center'], truth))
            counter['center_constant'] = constant_center(model, proof, truth, base, old.FOLD)
        result['risk'][name] = quality
        result['counterfactual'][name] = counter
        result['examples'][name] = examples(a, truth, event, model, row)
    result['examples']['early_center'] = examples(a, truth, event, models['early'],
                                                 receipts['early_center'])
    return result


def main(out, root, bounds, prior, previous, trained, pin, cache, cache_pin):
    old.check(bounds, old.BANK)
    old.check(prior, c24.PREV)
    info = old.check(cache, cache_pin)
    require(info['bounds'] == old.BANK and info['parent'] == c24.PREV
            and info['script'] == digest(bank.__file__)
            and info['sources'] == {k: list(v) for k, v in d.RUNS.items()}, 'C5 parent mismatch')
    keys = ('base', 'ids', 'wide', 'old', 'gap', 'low', 'H', 'Z', 'RGB', 'c16', 'counts')
    a = old._npz(cache/'panel.npz', info['panel'], keys)
    counts = a['counts']
    require(a['base'].shape == SHAPE and a['ids'].shape == (d.N, 2, 9)
            and counts.shape == (d.N, 2, 9, 3) and counts.dtype.kind in 'iu'
            and ((counts >= 0) & (counts <= 1024)).all()
            and (np.diff(counts.astype(int), axis=-1) >= 0).all()
            and all(len(np.unique(ids)) == 18 for ids in a['ids']), 'C5 physical bank')
    models = predictions(previous, C24) | predictions(trained, pin, cache=cache_pin)
    plans = policies({k: a[k] for k in ('low', 'RGB', 'ids')}, models)
    schedule_pin = d.seal(out/'plans.npz', plans)
    plans = old._npz(out/'plans.npz', schedule_pin, plans)
    receipts = {}
    for key in plans:
        if key.endswith('_plan'):
            name = key.removesuffix('_plan')
            receipts[name] = replay(a['base'], plans[key], plans[name+'_keep'],
                                    lambda i, s, pos, j: counts[i, s, pos, j])
    decisions = {name+'_'+k: x for name, row in receipts.items() for k, x in row.items()}
    action_pin = d.seal(out/'decisions.npz', decisions)
    truth, event = old.label(root, a)
    private = d.seal(out/'private.npz', dict(truth=truth, event=event, base=a['base'], ids=a['ids']))
    summary = report(a, truth, event, models, plans, receipts)
    dump(out/'done.json', dict(script=digest(__file__), inputs=dict(cache=cache_pin, C24=C24,
         C25=pin, bounds=old.BANK, prior=c24.PREV, sources=d.RUNS), plans=schedule_pin,
         decisions=action_pin, private=private, summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:7]), sys.argv[7], Path(sys.argv[8]), sys.argv[9])
