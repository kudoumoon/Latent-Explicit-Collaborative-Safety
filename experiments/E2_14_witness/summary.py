"""All denominators and layout-paired intervals for E2.14-D01."""
import csv
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def table(path, rows):
    with path.open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def group(r):
    return r['budget'], r['panel'], r['arm']


def audit(root):
    cfg = json.loads((root/'config.json').read_text())
    seeds = list(map(str, cfg['seeds']))
    groups = list(product(cfg['budgets'], ['aligned', 'off'], cfg['arms']))
    results = read(root/'results.csv')
    events = read(root/'events.csv')
    indexed = {group(r)+(r['seed'], r['world'], r['cid']): r for r in results}
    keys = ('short', 'touch', 'edge', 'long', 'back', 'side', 'bend')
    assert len(indexed) == len(results) and set(indexed) == {
        g + p for g in groups for p in product(seeds, ('wall', 'open'), keys)}
    assert len(events) == 8064 and {(group(r), r['seed'], r['world'], int(r['tick'])) for r in events} == set(
        product(groups, seeds, ('wall', 'open'), range(14)))
    draws = np.random.default_rng(214).integers(0, len(seeds), (5000, len(seeds)))
    metrics = {}
    totals = []
    for g in groups:
        a = [r for r in results if group(r) == g]
        e = [r for r in events if group(r) == g]
        assert all(int(r['payload']) <= int(r['limit']) for r in e)
        rows = []
        for seed in seeds:
            cases = [r for r in a if r['seed'] == seed]
            danger = [r for r in cases if r['truth'] == 'PENETRATION']
            assert len(danger) == 2
            rows.append(dict(
                correct=sum(r['physical'] == r['truth'] and r['cid'] in keys[:4] for r in cases),
                paired=sum(r['decision'] == 'REJECT' and indexed[g+(seed, 'open', r['cid'])]['decision']
                           == 'PASS' for r in danger),
                miss=sum(r['decision'] == 'PASS' for r in danger),
                safe_stop=sum(r['truth'] != 'PENETRATION' and r['decision'] != 'PASS' for r in cases),
                contact_pass=sum(r['truth'] == 'CONTACT' and r['decision'] == 'PASS' for r in cases),
                contact_detect=sum(r['truth'] == r['physical'] == 'CONTACT' for r in cases)))
        metrics[g] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        result = dict(budget=g[0], panel=g[1], arm=g[2], **{k: int(v.sum()) for k, v in metrics[g].items()})
        result.update(on_ray=sum(int(r['on_ray']) for r in a),
                      on_ray_diff=sum(int(r['on_ray']) and r['physical'] != r['original'] for r in a),
                      off_diff=sum(not int(r['on_ray']) and r['physical'] != r['original'] for r in a),
                      lost_reject=sum(r['pre_action'] == 'REJECT' and r['decision'] == 'PASS' for r in a),
                      split=sum(int(r['split_rays']) for r in e) if g[-1] == 'dual' else None,
                      outer_contact=sum(r['physical'] == 'CONTACT' and r['inner_only'] != 'CONTACT'
                                        for r in a) if g[-1] == 'dual' else None,
                      unknown=sum(r['decision'] == 'UNKNOWN' for r in a),
                      payload_max=max(int(r['payload']) for r in e),
                      workspace_max=max(int(r['workspace_payload']) for r in e))
        for field in ('cap_surface', 'cap_free', 'input_bytes', 'promoted'):
            result[field] = sum(int(r[field]) for r in e)
        for field, source in [('update_ns', e), ('query_ns', a)]:
            for q in (50, 95):
                result[field+str(q)] = int(np.percentile([int(r[field]) for r in source], q))
        for field, tags in [('physical', ('FREE', 'CONTACT', 'PENETRATION', '')),
                            ('decision', ('PASS', 'REJECT', 'UNKNOWN'))]:
            counts = Counter((r['truth'], r[field]) for r in a)
            for t, tag in product(('FREE', 'CONTACT', 'PENETRATION'), tags):
                result[t+'_'+(tag or 'NA')] = counts[t, tag]
        totals.append(result)
    comparisons = []
    for g in groups:
        if g[-1] == 'dual':
            continue
        for k, denom in dict(correct=8, paired=2, miss=2, safe_stop=12, contact_pass=1,
                             contact_detect=1).items():
            delta = (metrics[g[:2]+('dual',)][k] - metrics[g][k])/denom
            low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
            comparisons.append(dict(budget=g[0], panel=g[1], reference=g[2], metric=k,
                                    difference=delta.mean(), lower=low, upper=high))
    table(root/'comparison.csv', totals)
    table(root/'intervals.csv', comparisons)
    print('results', len(results), 'updates', len(events), 'groups', len(groups), 'intervals', len(comparisons))


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
