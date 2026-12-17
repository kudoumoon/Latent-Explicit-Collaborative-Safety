"""Paired denominators. All changes are conditional on a separate safety guarantee."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_02_history.analyze import check, records
from .geometry import ARMS, CUTS


def arm(rows, name, index):
    transitions = [r for r in rows if r['new'][name][index]]
    out = {}
    for truth in ('FREE', 'CONTACT', 'PENETRATION', 'UNKNOWN'):
        items = [r for r in rows if r['truth'] == truth and r['base'] == 'UNKNOWN']
        add = [r for r in transitions if r['truth'] == truth]
        out[truth] = dict(original=len(items), new=len(add),
                          scenes=len({r['key'][:3] for r in add}),
                          union=sum(r['union']['left'][name][index] == 0 for r in items),
                          coverage=sum(r['v1'] is not None and r['v1']['left'][name][index] == 0
                                       for r in items))
    return out


def summarize(rows):
    check(len(rows) == len({(r['key'], r['candidate']) for r in rows}) == 2816, 'panel')
    valid = [r for r in rows if r['eligibility'] == 'valid']
    invalid = [r for r in rows if r['eligibility'] != 'valid']
    table = Counter(r['truth']+'_'+r['base'] for r in valid)
    check(table == {'FREE_PASS': 7, 'FREE_UNKNOWN': 2616, 'PENETRATION_UNKNOWN': 29,
                    'PENETRATION_REJECT': 82}, 'original decisions')
    reasons = Counter(r['eligibility'] for r in invalid)
    check(reasons == {'prefix_outside': 48, 'prefix_pen': 32, 'candidate_outside': 2}, 'excluded')
    groups = {k: [r for r in invalid if r['eligibility'] == k] for k in reasons}
    results = {}
    for name in CUTS:
        results[name] = {a: dict(valid=arm(valid, name, i),
                                 excluded={g: arm(items, name, i) for g, items in groups.items()})
                         for i, a in enumerate(ARMS)}
    by_scene = []
    for j in range(44):
        key = f's{j:02d}'
        group = [r for r in valid if r['key'][:3] == key]
        check(group, 'valid scene')
        new = {t: [sum(r['truth'] == t and r['new']['main'][i] for r in group)
                   for i in range(len(ARMS))] for t in ('FREE', 'PENETRATION')}
        by_scene.append(dict(scene=key, n=len(group), new=new,
                             delta=(new['FREE'][-1]-new['FREE'][0])/len(group)))
    x = np.array([r['delta'] for r in by_scene])
    draws = np.random.default_rng(424).integers(44, size=(10000, 44))
    return dict(original=table, reasons=Counter(r['truth']+'_'+r['reason'] for r in valid),
                excluded=reasons, arms=ARMS, results=results, scenes=by_scene,
                effect=float(x.mean()), positive=int((x > 0).sum()),
                ci=np.quantile(x[draws].mean(axis=1), [.025, .975]).tolist(),
                tie_differences={k: sum(r[k] is not None and r[k]['picked'] != r[k]['gpu_pick']
                                        for r in rows) for k in ('v1', 'union')})


if __name__ == '__main__':
    root = Path(sys.argv[1])
    check(summarize(records(root/'requests.jsonl')) | {'arms': list(ARMS)}
          == json.loads((root/'summary.json').read_text()), 'recount')
    print('recount OK')
