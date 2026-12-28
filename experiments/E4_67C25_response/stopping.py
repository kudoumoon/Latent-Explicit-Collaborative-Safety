"""Post hoc evaluation of continue/stop signals. No second reply before the seal."""
from pathlib import Path
import sys

import numpy as np
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C17_intent.natural import select
from wms.safemove import require
from . import chosen, rays


def signals(state, risk, after, q):
    require(all(x.shape == state.shape and ((x >= 0) & (x <= 1)).all()
                for x in (risk, after, q)) and np.isin(state, rays.STATES).all(), 'reply')
    conflict = state == 'LOCAL_REFUTATION'
    eligible = (state == 'CHECKED_MISS') | conflict
    triggers = dict(always=eligible, never=np.zeros_like(eligible), risk=risk >= .5,
                    updated=after >= .5, proof=q >= .5, joint=after*q >= .5,
                    refuted=conflict, intact=~conflict, either=conflict | (q >= .5),
                    both=conflict & (q >= .5))
    return {k: eligible & v for k, v in triggers.items()}


def links(trained, pin, controller, chosen_pin, audit, ray_pin):
    t = check(trained, pin)
    a = check(controller, chosen_pin)
    r = check(audit, ray_pin)
    require(a['inputs']['C25'] == pin and r['chosen'] == chosen_pin and t['panel'] == 'c5',
            'parent')
    model = chosen.predictions(trained, pin, cache=a['inputs']['cache'])['early']
    names, state, old = select(audit/'events.npz', r['events'], ['policies', 'state', 'old'])
    require(tuple(names) == rays.POLICIES, 'ray order')
    actions = {}
    for start in ('early', 'early_center'):
        reply = state[rays.POLICIES.index(start), 0]
        for suffix in ('', '_static'):
            key = start+suffix
            plan, = select(controller/'plans.npz', a['plans'], [key+'_plan'])
            ref, _ = chosen.schedule(model['chance'], None if suffix else model['conditional'],
                                     center=start.endswith('center'))
            require(np.array_equal(plan, ref), 'frozen shortlist')
            i = (*np.indices(reply.shape), plan[0])
            next_q = model['conditional'][(*i, plan[1])]
            for name, issued in signals(reply, model['risk'], model['after'][i], next_q).items():
                actions[key+'__'+name] = issued
            actions[key+'__old'] = actions[key+'__always'] & (old[rays.POLICIES.index(start), 0] > 0)
    return actions, a


def replay(out, controller, a, masks):
    preds = {}
    for key, take in masks.items():
        name = key.split('__')[0]
        points, verdict = select(controller/'decisions.npz', a['decisions'],
                                 [name+'_points', name+'_verdict'])
        require(np.array_equal(points[1] >= 0, masks[name+'__always'])
                and np.array_equal(points[1] >= 0, points[0] == 0)
                and int((points[0] >= 0).sum()) == 640 and not (take & (points[1] < 0)).any(),
                'paid trace')
        preds[key] = np.where(take, verdict[1], verdict[0])
    return chosen.d.seal(out/'decisions.npz', preds)


def score(y, event, base, decisions, masks):
    danger = (y == 'PENETRATION') & (base == 'PASS')
    report = {}
    for key, verdict in decisions.items():
        arm, method = key.split('__')
        first = decisions[arm+'__never']
        all_reads = decisions[arm+'__always']
        opportunity = danger & (first == 'PASS') & (all_reads == 'REJECT')
        n, total = int(masks[key].sum()), int(masks[arm+'__always'].sum())
        k, maximum = int((masks[key] & opportunity).sum()), int(opportunity.sum())
        require(total > 0 and (verdict[opportunity] == 'REJECT').sum() == k, 'coverage')
        remain = np.argwhere(danger & (verdict == 'PASS'))
        cases = [dict(history=int(i), side=int(s), length=chosen.old.fb.LENGTH[j],
                      event=str(event[i])) for i, s, j in remain]
        report.setdefault(arm, {})[method] = dict(
            **chosen.d.counts(y, base, verdict), first=640, pool=total, second=n, stopped=total-n,
            reads=640+n, pixels=(640+n)*1024, eligible_gain=maximum, recovered=k,
            lost=maximum-k, recall=k/maximum if maximum else None, random_expected=maximum*n/total,
            remaining=cases)
    return report


def main(out, trained, pin, controller, chosen_pin, audit, ray_pin):
    masks, a = links(trained, pin, controller, chosen_pin, audit, ray_pin)
    seal = chosen.d.seal(out/'triggers.npz', masks)
    masks = chosen.old._npz(out/'triggers.npz', seal, masks)
    result = replay(out, controller, a, masks)
    decisions = chosen.old._npz(out/'decisions.npz', result, masks)
    truth, event, base = select(controller/'private.npz', a['private'], ('truth', 'event', 'base'))
    report = score(truth, event, base, decisions, masks)
    dump(out/'done.json', dict(script=digest(__file__), inputs=[pin, chosen_pin, ray_pin],
         triggers=seal, decisions=result, summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    args = sys.argv[1:]
    main(Path(args[0]), Path(args[1]), args[2], Path(args[3]), args[4], Path(args[5]), args[6])
