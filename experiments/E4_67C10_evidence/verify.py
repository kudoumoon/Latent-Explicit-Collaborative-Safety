"""Independent replay of sealed nominations. Full depth is evaluator-only."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C2_local.run import check, sha
from experiments.E4_67C9_motion.prepare import save


def read(folder, name):
    check(sha(folder/(name+'.npz')) == json.loads((folder/'done.json').read_bytes())[name],
          'mismatch '+name)
    with np.load(folder/(name+'.npz')) as f:
        return dict(f)


def report(sub, hit, miss, pen, free, contact, outside, addr, score):
    def n(mask):
        return int(mask[sub].sum())
    rescued = hit & miss
    tab = dict(hits=n(hit), rescued=n(rescued), rescued_new=n(rescued & outside),
               outside_hits=n(hit & outside), false_free=n(free & hit),
               false_contact=n(contact & hit),
               opened=sum(len(set(a)) for a in addr[sub].reshape(-1, 6)),
               without_support=n(~hit), dangerous_without_support=n(~hit & pen))
    if score is not None:
        check(np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all(), 'bad scores')
        conf = score >= .9
        tab.update(high=n(conf), correct_high=n(conf & hit), high_false_free=n(conf & free),
                   high_false_contact=n(conf & contact),
                   precision=n(conf & hit)/n(conf) if n(conf) else None,
                   proposal_brier=float(np.mean((score[sub]-hit[sub])**2)))
    return tab


def main(out, panel, model):
    check(sha(panel/'done.json') == json.loads((model/'done.json').read_bytes())['panel'],
          'different panels')
    pred, views = read(model, 'pred'), read(panel, 'blind')
    targets = read(panel, 'targets')
    row, length = np.arange(336)[:, None], np.arange(3)
    truth = targets['count'] > 0
    check(truth.shape == (336, 390, 3) and (np.diff(truth.astype(int), axis=-1) >= 0).all(),
          'swept sets')
    full, pool = truth.any(1), truth[row, views['loc']].any(1)
    pen, free, contact = [targets['y'] == label for label in ('PENETRATION', 'FREE', 'CONTACT')]
    miss = pen & (targets['prior'] == 'PASS')
    outside = full & ~truth[row, views['old'][:, None], length]
    check((pen | free | contact).all() and miss.sum() == 28 and outside.sum() == 20
          and (miss & outside).sum() == 4, 'C8-H reference')
    def num(a):
        return int(a.sum())
    summary = dict(actions=num(pen | free | contact), penetration=num(pen), free=num(free),
                   contact=num(contact), full=num(full), pool=num(pool), out_of_pool=num(full & ~pool),
                   full_disagrees=num(full != pen), v3_miss=num(miss),
                   outside=num(outside), residual=num(miss & outside))
    segments = {'all': np.arange(336)}
    segments.update({f'family_{i}': np.arange(56*i, 56*(i+1)) for i in range(6)})
    result = dict(support=summary)
    entries = {}
    for segment, sub in segments.items():
        result[segment] = {}
        for name, addr in pred.items():
            if name.startswith('score_'):
                continue
            check(addr.shape == pen.shape and ((addr >= 0) & (addr < 390)).all(), 'addresses')
            hit = truth[row, addr, length]
            if segment == 'all':
                entries[name] = hit
            tab = report(sub, hit, miss, pen, free, contact, outside, addr, pred.get('score_'+name))
            if not name.endswith('_individual'):
                check(tab['opened'] == len(sub), 'budget')
            result[segment][name] = tab
        result[segment]['eligible'] = dict(full=num(full[sub]), outside=num(outside[sub]),
                                           v3_miss=num(miss[sub]), pool=num(pool[sub]))
    np.savez(out/'hits.npz', **entries, y=targets['y'], miss=miss, outside=outside, full=full, pool=pool)
    save(out/'summary.json', result)
    save(out/'done.json', dict(hits=sha(out/'hits.npz'), summary=sha(out/'summary.json'),
                              upstream=sha(model/'done.json'), panel=sha(panel/'done.json')))
    print(summary, flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
