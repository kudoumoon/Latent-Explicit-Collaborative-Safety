"""Post hoc, fixed C25 q crossover. Masks are sealed before fetching evaluation labels."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from . import serve

c, s, d = serve.c, serve.s, serve.d


def options(x, geometry, more, center):
    menu = {}
    for name in ('early','C24_H','whole_none','prefix_none','prefix_blind','prefix_drop'):
        menu[name] = dict(chance=x[name+'__chance'], conditional=x[name+'__conditional'])
    menu.update({k: more[k] for k in ('geo','roll')})
    indices = {}
    for name,row in menu.items():
        plans = c.schedule(row['chance'],row['conditional'],center=center)[0]
        indices[name] = plans[int(center)]
        if center and name in ('early','C24_H','prefix_none'):
            indices[name+'_static'] = c.schedule(row['chance'],center=True)[0][1]
    for name, z in geometry.items():
        indices[name] = c.schedule(z,center=center)[0][int(center)]
    return indices


def wave(z, danger, valid, caps):
    values = z[valid]
    hit = danger[valid]
    return {str(v):serve.tie_stats(values,hit,v) for v in caps}


def main(out, seg, pin, cache, earlier, ev, seal, labels):
    info = c.old.check(seg, pin)
    meta = c.old.check(ev, seal)
    require(meta['trained'] == pin and meta['C25'] == s.PIN and meta['cache'] == s.CACHE and
            digest(ev/'scores.npz') == meta['scores'], 'crossover pins')
    with np.load(ev/'scores.npz', allow_pickle=False) as f:
        x = dict(f)
    more = c.predictions(earlier, s.PIN, cache=s.CACHE)
    fields = ('base','ids','low','RGB')
    a = dict(zip(fields, s.fit.cf.b.select(cache/'panel.npz', c.old.check(cache, s.CACHE)['panel'],
                                          fields), strict=True))
    base = a['base']
    starts = base == 'PASS'
    geometry = c.simple(a)
    schedules = {}
    for stage, center in (('self',False),('center',True)):
        options_for_step = options(x,geometry,more,center)
        q = x['early__conditional'][...,4,:] if center else x['early__chance']
        for name, choice in options_for_step.items():
            key = stage+'__'+name
            schedules[key] = choice
            schedules[key+'__q'] = serve.pick(q,choice)
    proposals = d.seal(out/'policies.npz', schedules)
    bank = c.old._npz(seg/'physical.npz', info['physical'], ('counts','ids','refuted'))
    require(np.array_equal(bank['ids'],a['ids']), 'address roster')
    counts = bank['counts']
    receipts = {}
    for key,index in schedules.items():
        if key.endswith('__q'):
            continue
        center = key.startswith('center__')
        earlier_hit = starts & (counts[...,4] > 0) if center else np.zeros_like(starts)
        valid = starts & ~earlier_hit
        bought = valid & (schedules[key+'__q'] >= .5)
        proof = serve.pick(counts,index) > 0
        receipts[key+'__full'] = earlier_hit | (valid & proof)
        receipts[key+'__bought'] = bought
        receipts[key+'__reject'] = earlier_hit | (bought & proof)
    decisions = d.seal(out/'decisions.npz',receipts)
    truth, = s.fit.cf.b.select(labels/'private.npz',c.old.check(labels,serve.e.PRIOR)['private'],
                               ('truth',))
    danger = truth == 'PENETRATION'
    result = {}
    for stage, center in (('self',False),('center',True)):
        valid = starts & (counts[...,4] == 0) if center else starts
        fixed = int(starts.sum()) if center else 0
        earlier_key = stage+'__early'
        reference = receipts[earlier_key+'__bought']
        budgets = (4,172,204) if center else (28,326)
        arms, ranking = {}, {}
        for key,index in schedules.items():
            if not key.startswith(stage+'__') or key.endswith('__q'):
                continue
            name = key.split('__')[1]
            active = receipts[key+'__bought']
            verdict = receipts[key+'__reject']
            diff = (schedules[earlier_key] != index) & valid
            full = receipts[key+'__full']
            success = full & danger
            outcomes = d.counts(truth,base,np.where(verdict,'REJECT',base))
            arms[name] = dict(outcomes, queries=fixed+int(active.sum()), variable=int(active.sum()),
                              full=int(success.sum()), changed=int(diff.sum()),
                              changed_danger=int((diff & danger).sum()), add=int((active & ~reference).sum()),
                              removed=int((~active & reference).sum()),
                              lost_at_gate=int((~active & success & valid).sum()),
                              families=[dict(calls=int(active[c.old.FOLD == k].sum()),
                                        fixed=int((verdict & danger)[c.old.FOLD == k].sum()))
                                        for k in range(6)],
                              q_queue=wave(schedules[key+'__q'],success,valid,budgets))
        hit = receipts[stage+'__prefix_none__full'] & danger
        for name in ('C24_H','early','whole_none','prefix_none'):
            v = x[name+'__after'][...,4] if center else x[name+'__risk']
            ranking[name] = wave(v,hit,valid,budgets)
        result[stage] = dict(n=int(valid.sum()), scenarios=arms, priority_on_prefix=ranking)
    dump(out/'done.json', dict(script=digest(__file__), evaluation=seal, training=pin,
         inputs=[s.CACHE,s.PIN,serve.e.PRIOR], policies=proposals, decisions=decisions,
         summary=dump(out/'summary.json',result)))


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],*map(Path,sys.argv[4:7]),
         sys.argv[7],Path(sys.argv[8]))
