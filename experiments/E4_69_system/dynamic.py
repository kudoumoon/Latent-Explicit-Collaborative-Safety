"""C18/C22 development ledger replay. No new inference or simulated execution."""
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

from docs.goal.E4_68E import verify_live as audit

PINS = {
    'D/d68live1': '5fd22c3fdff2eff63f63af559ea67bd929511fded99d50ca0eb547f8faf70c83',
    'E/e68live1': '8e71f16984d1e14cf2b7ebaad873d2776d5e0925b598d9511b50816a5b2512ab',
    'E/e68future1': '7543d6749576a0d01a1b49b0d28d4ba69f5b864d1fa6cf99b4bf7eb31dfc69c5',
}
TRUTH = ('PENETRATION', 'FREE', 'CONTACT')
STATES = ('PASS', 'REJECT', 'UNKNOWN')
FIELDS = ('fresh', 'carry')
ROOT = Path('docs/goal')
need = audit.need


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    receipts = []
    for key, pin in PINS.items():
        path = ROOT / ('E4_68' + key + '.receipt.json')
        need(digest(path) == pin, key)
        receipts.append(json.loads(path.read_bytes()))
    d, e, f = receipts
    need(d['parents'] == [e['parents']['folder'], e['parents']['fresh']]
         and f['parent'] == PINS['E/e68live1'], 'ancestry')
    for path, receipt in zip(('D_update/dynamic', 'E_foresight/live', 'E_foresight/future'),
                             receipts, strict=True):
        need(digest(Path('experiments/E4_68' + path + '.py')) == receipt['script'], path)
    need(digest(Path(audit.__file__)) ==
         'e9b831a1b1d13c9a591aa5cfc3859db6cd26787b1f9e7a3d61cfd048c3928c31', 'audit')
    actions = ROOT / 'E4_68D/d68live1.actions.csv'
    need(digest(actions) == d['files']['actions.csv'], 'actions')
    for filename, pin in {
        'e68live1.predictions.csv': e['predictions'], 'e68live1.reviews.csv': e['reviews'],
        'e68live1.json': e['summary'], 'e68future1.train.json': f['fits'],
        'e68future1.json': f['summary'], 'e68future1.choices.csv': f['files']['choices.csv'],
    }.items():
        need(audit.digest(filename) == pin, filename)
    return actions


def freeze(rows, pending, arms):
    """Only pre-query decisions. No label, scenario, realized count or score in the key."""
    plans = defaultdict(dict)
    for row in rows:
        arm, cost, mode = row['arm'], int(row['cost']), row['mode']
        key = audit.request(row)
        need(arm in arms and cost in audit.COSTS and audit.MODES.get(mode) == cost
             and (arm not in audit.TAGS or mode == arm + str(cost)), 'invalid plan')
        plan = plans[arm, cost]
        need(key not in plan, 'duplicate request or branch-specific plan')
        plan[key] = mode
    need(set(plans) == set(itertools.product(arms, audit.COSTS))
         and all(set(p) == pending for p in plans.values()), 'missing plans')
    return dict(plans)


def census(rows, keys):
    panels = {s: {} for s in audit.SCENES}
    shared = {}
    for row in rows:
        k = audit.request(row)
        scene = row['scene']
        gap = float(row['gap'])
        label = 'PENETRATION' if gap < -.001 else 'FREE' if gap > .001 else 'CONTACT'
        states = tuple(row[name] for name in ('initial', 'v3', 'c17'))
        need(scene in panels and k not in panels[scene] and math.isfinite(gap)
             and row['truth'] == label and all(x in STATES for x in states)
             and shared.setdefault(k, states) == states, 'invalid departure or truth')
        panels[scene][k] = row
    need(all(set(p) == keys for p in panels.values()), 'incomplete census')
    return panels, {k for k, v in shared.items() if v[0] == 'UNKNOWN'}


def paired(truth, before, after):
    counts = Counter(zip(truth, before, after, strict=True))
    return {t: {a: {b: counts[t, a, b] for b in STATES} for a in STATES} for t in TRUTH}


def summarize(truth, decisions, extra, controls):
    counts = Counter(zip(truth, decisions, strict=True))
    return dict(n=len(truth), extra_columns=extra,
                total_columns=None if extra is None else 416*len(truth)+extra,
                by_truth={t: {s: counts[t, s] for s in STATES} for t in TRUTH},
                paired={k: paired(truth, v, decisions) for k, v in controls.items()})


def replay(keys, initial, scene, plan, cost, reviews, field):
    decisions = []
    spent = 0
    for key, state in zip(keys, initial, strict=True):
        need((key in plan) == (state == 'UNKNOWN'), 'review eligibility')
        if key in plan:
            r = reviews[scene, key, plan[key]]
            need(int(r['cost']) == cost and r[field] in STATES, 'budget or state')
            spent += int(r['cost'])
            state = r[field]
        decisions.append(state)
    return decisions, spent


def run(out):
    actions = verify()
    keys = list(itertools.product(range(108), range(2), range(3)))
    with actions.open(newline='') as stream:
        panels, pending = census(csv.DictReader(stream), set(keys))
    expected = audit.read('e68future1.json')['choices']
    need(len(expected) == 90 and len(pending) == 189, 'roster')
    plans = freeze(audit.rows('e68future1.choices.csv'), pending, set(expected))
    # The original verifier checks clock, paid counts, decision receipts and per-mode tables.
    departure, reviews = audit.live()
    need(departure == sorted(pending), 'review alignment')
    for (scene, key, mode), r in reviews.items():
        action = panels[scene][key]
        need(action['truth'] == r['truth'] and float(action['gap']) == float(r['gap']),
             'D/E reference mismatch')
    result = dict(receipts=PINS, scope='Archived simulated decisions, 108 shared histories. '
                  'Static V3/C17 costs unavailable. No execution. Paired rows are baseline, '
                  'columns are candidate. No oracle arms.', scenes={})
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'entries.csv'
    with path.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('scene history side prefix truth v3 c17 initial arm cap mode columns fresh carry'.split())
        for scene, panel in panels.items():
            records = [panel[k] for k in keys]
            truth, v3, c17, initial = [[r[name] for r in records]
                                      for name in ('truth', 'v3', 'c17', 'initial')]
            routes = {}
            result['scenes'][scene] = dict(
                v3=summarize(truth, v3, None, {}),
                c17=summarize(truth, c17, None, {'v3': v3}),
                initial=summarize(truth, initial, 0, {'v3': v3, 'c17': c17}), routes=routes)
            for cost in audit.COSTS:
                grid = routes[str(cost)] = {}
                states = {(a, field): replay(keys, initial, scene, plans[a, cost], cost,
                                              reviews, field) for a in sorted(expected) for field in FIELDS}
                for arm in sorted(expected):
                    grid[arm] = {}
                    plan = plans[arm, cost]
                    for field in FIELDS:
                        dec, spent = states[arm, field]
                        controls = {'initial': initial, 'near': states['near', field][0],
                                    'stab': states['stab', field][0]}
                        if field == 'carry':
                            controls['same_plan_fresh'] = states[arm, 'fresh'][0]
                        if arm.startswith('signed'):
                            for ref in ('geometry', 'opposite'):
                                name = arm.replace('signed', ref, 1)
                                controls[name] = states[name, field][0]
                        grid[arm][field] = summarize(truth, dec, spent, controls)
                    check = expected[arm][str(cost)]
                    fresh, carry = (states[arm, f][0] for f in FIELDS)
                    picked = Counter(carry[i] for i, k in enumerate(keys) if k in plan)
                    need(spent == check['cost'] == cost*189, 'cost mismatch')
                    audit.check(check['scenes'][scene], (arm, cost, scene), allow=picked['PASS'],
                                reject=picked['REJECT'], pending=picked['UNKNOWN'])
                    for i, k in enumerate(keys):
                        writer.writerow((scene, *k, truth[i], v3[i], c17[i], initial[i], arm, cost,
                                         plan.get(k, ''), 416 + (cost if k in plan else 0),
                                         fresh[i], carry[i]))
    result['entries_sha256'] = digest(path)
    with (out / 'dynamic.json').open('x') as stream:
        json.dump(result, stream, sort_keys=True, separators=(',', ':'), allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
