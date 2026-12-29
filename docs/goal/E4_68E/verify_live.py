"""Check the adjacent public E2 and E3 ledgers with Python 3.10+.

This verifies recorded timing, outcomes and charges. Raw sensor data, model
scores and complete negative address mappings are outside these public files.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SCENES = ('inward', 'fixed', 'outward')
COSTS = (1, 4, 16, 32)
TAGS = ('near', 'spread', 'left', 'right', 'mixed', 'cover', 'stab')
MODES = {tag + str(b): b for tag in TAGS for b in COSTS}
BUDGETS = (1, 2, 4, 8)
SEEDS = ('2401', '6801', '6802')


def need(condition, context):
    if not condition:
        raise ValueError(context)


def check(record, context, **expected):
    for key, value in expected.items():
        need(record[key] == value, (context, key, record[key], value))


def read(name):
    return json.loads((ROOT / name).read_bytes())


def rows(name):
    with (ROOT / name).open(encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


def digest(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def receipts():
    live, future, share = [read('e68' + job + '1.receipt.json')
                           for job in ('live', 'future', 'share')]
    check(live, 'live', predictions=digest('e68live1.predictions.csv'),
          reviews=digest('e68live1.reviews.csv'), summary=digest('e68live1.json'))
    check(future, 'future', parent=digest('e68live1.receipt.json'),
          fits=digest('e68future1.train.json'), summary=digest('e68future1.json'))
    need(future['files']['choices.csv'] == digest('e68future1.choices.csv'), 'choices')
    check(share, 'share', seal=digest('e68share1.seal.json'), **read('e68share1.seal.json'))
    check(share, 'share', config=digest('e68share1.config.json'),
          training=digest('e68share1.train.json'), summary=digest('e68share1.json'),
          files={'summary.json': share['summary'], 'share_actions.csv': digest('e68share1.share_actions.csv'),
                 'share_reads.csv': digest('e68share1.share_reads.csv')})


def request(row):
    return int(row['history']), int(row['side']), int(row['prefix'])


def live():
    report = read('e68live1.json')
    check(report, 'E2', pending=189, actions=648, histories=108, initial_cost=648*416,
          scenes=list(SCENES))
    costs = dict(MODES, all416=416)
    need(set(report['modes']) == set(costs), 'review plans')
    predictions, departure = {}, {}
    for row in rows('e68live1.predictions.csv'):
        i, s, j = k = request(row)
        scene, mode = row['scene'], row['mode']
        key = scene, k, mode
        need(0 <= i < 108 and s in (0, 1) and j in (0, 1, 2) and
             float(row['length']) == (.4, .6, .8)[j], key)
        prior = tuple(row[f] for f in ('decision', 'acquired', 'nearest_col', 'nearest_depth',
                                       'arrival', 'old_margin', 'bound_margin', 'old_points',
                                       'needed', 'reachable'))
        q, t = map(float, prior[:2])
        need(departure.setdefault(k, prior) == prior and 0 < t == q - .125 < q <= .75, key)
        need(scene in SCENES and key not in predictions and int(row['cost']) == costs[mode], key)
        need(0 <= int(row['left_carry']) <= min(int(row['left']), int(row['reachable'])), key)
        need(sum(int(row[f]) for f in ('missing', 'occluded', 'same', 'refuted'))
             == int(row['old_points']), key)
        for field, count in [('fresh', 'left'), ('carry', 'left_carry')]:
            rejected = float(row['fresh_margin']) < 0
            state = 'REJECT' if rejected else 'UNKNOWN' if int(row[count]) else 'PASS'
            need(row[field] == state, (key, field))
        predictions[key] = row
    need(len(departure) == 189 and len(predictions) == 189*3*29, 'prediction grid')

    reviews, labels = {}, {}
    for row in rows('e68live1.reviews.csv'):
        scene, k, mode = key = row['scene'], request(row), row['mode']
        p = predictions[key]
        need(mode in MODES and key not in reviews and all(p[f] == row[f] for f in p.keys() & row.keys()), key)
        gap, stop = float(row['gap']), float(row['stop'])
        truth = 'PENETRATION' if gap < -.001 else 'FREE' if gap > .001 else 'CONTACT'
        need(math.isfinite(gap) and math.isfinite(stop) and stop >= -.001 and truth == row['truth'], key)
        ref = truth, gap, stop, row['intrinsic']
        need(labels.setdefault((scene, k), ref) == ref, key)
        dangerous, state = truth == 'PENETRATION', row['carry']
        need(state == 'UNKNOWN' or state == ('REJECT' if dangerous else 'PASS'), key)
        check(row, key, resolved=str(state != 'UNKNOWN'),
              unresolved_danger=str(dangerous and state == 'UNKNOWN'),
              resolved_danger=str(state == 'REJECT'), resolved_legal=str(state == 'PASS'),
              false_pass='False', false_reject='False')
        bad, good = int(row['possible_danger']), int(row['possible_legal'])
        need(0 <= bad and 0 <= good and bad + good + int(row['eliminated']) == 9 and
             int(row['eliminated']) == 3*int(row['displaced']) and
             int(row['eliminated_danger']) + int(row['eliminated_legal']) == int(row['eliminated']) and
             row['branch_ambiguous'] == str(bad > 0 and good > 0) and
             (not bad or state != 'PASS') and (not good or state != 'REJECT'), key)
        reached = int(p['reachable'])
        need(int(row['removed']) == reached - int(row['left_carry']) and
             math.isclose(float(row['shrink']), int(row['removed']) / reached), key)
        reviews[key] = row
    need(len(reviews) == 189*3*28, 'review grid')

    near32_gaps = Counter()
    for mode, cost in costs.items():
        summary = report['modes'][mode]
        check(summary, mode, cost=cost, extra=189*cost)
        for scene in SCENES:
            table = summary['scenes'][scene]
            for field in ('fresh', 'carry'):
                # The remaining 459 initial decisions are reported only in aggregate.
                counts = Counter(FREE_PASS=325, PENETRATION_REJECT=134)
                for k in departure:
                    state = predictions[scene, k, mode][field]
                    full = predictions[scene, k, 'all416'][field]
                    need(state == full or state == 'UNKNOWN', (scene, k, mode))
                    if mode == 'near32' and state != full:
                        near32_gaps[scene, field, full] += 1
                    counts[labels[scene, k][0] + '_' + state] += 1
                need(counts == Counter(table[field]), (mode, scene, field))
            if mode in MODES:
                selected = [reviews[scene, k, mode] for k in departure]
                for f in ('resolved', 'unresolved_danger', 'ambiguous', 'branch_ambiguous',
                          'false_pass', 'false_reject'):
                    need(table[f] == sum(r[f] == 'True' for r in selected), (scene, mode, f))
                for f in ('refuted', 'removed', 'eliminated_danger'):
                    need(table[f] == sum(int(r[f]) for r in selected), (scene, mode, f))
                need(math.isclose(table['mean_shrink'], math.fsum(float(r['shrink']) for r in selected)/189),
                     (scene, mode, 'mean_shrink'))
    # Only carry reproduces every all416 decision. Fresh alone loses 74 permits.
    need(near32_gaps == {('fixed', 'fresh', 'PASS'): 33, ('outward', 'fresh', 'PASS'): 41},
         ('near32 vs all416', near32_gaps))
    return sorted(departure), reviews


def future(keys, reviews):
    report = read('e68future1.json')
    fits = read('e68future1.train.json')
    need(set(fits) == set(report['errors']) and len(fits) == 18, 'model roster')
    for model, folds in fits.items():
        for f in range(3):
            fold = folds[str(f)]
            check(fold, (model, f), held=[j for j, k in enumerate(keys) if k[0]//36 == f])
            need(len(fold['losses']) == 24 and all(map(math.isfinite, fold['losses'])), (model, f))

    plans = defaultdict(dict)
    for row in rows('e68future1.choices.csv'):
        arm, b, k, mode = row['arm'], int(row['cost']), request(row), row['mode']
        plan = plans[arm, b]
        need(k not in plan and MODES[mode] == b and (arm not in TAGS or mode == arm + str(b)), (arm, b, k))
        plan[k] = mode
        need(int(row['resolved']) == sum(reviews[s, k, mode]['carry'] != 'UNKNOWN' for s in SCENES),
             (arm, k, mode))

    choices = report['choices']
    need(len(choices) == 90 and set(plans) == {(a, b) for a in choices for b in COSTS}, 'plan roster')
    for (arm, b), plan in plans.items():
        need(sorted(plan) == keys, (arm, b, 'request roster'))
        summary = choices[arm][str(b)]
        families = Counter()
        for scene in SCENES:
            selected = [reviews[scene, k, plan[k]] for k in keys]
            states = Counter(r['carry'] for r in selected)
            families.update(int(r['history'])//36 for r in selected if r['carry'] != 'UNKNOWN')
            check(summary['scenes'][scene], (arm, b, scene), allow=states['PASS'], reject=states['REJECT'],
                  pending=states['UNKNOWN'],
                  danger_pending=sum(r['unresolved_danger'] == 'True' for r in selected),
                  rescued=sum(r['fresh'] == 'UNKNOWN' and r['carry'] == 'PASS' for r in selected),
                  branch=sum(r['branch_ambiguous'] == 'True' for r in selected),
                  ambiguous=sum(r['ambiguous'] == 'True' for r in selected))
        check(summary, (arm, b), cost=189*b, resolved=sum(families.values()),
              per_family=[families[f] for f in range(3)])

    for j, b in enumerate(COSTS):
        common = clairvoyant = 0
        for k in keys:
            solved = [{s for s in SCENES if reviews[s, k, tag + str(b)]['carry'] != 'UNKNOWN'}
                      for tag in TAGS]
            common += max(map(len, solved))
            clairvoyant += len(set.union(*solved))
        need(common == report['upper']['common'][j] and clairvoyant == report['upper']['clairvoyant'][j], b)
    print(f"E2 verified {len(reviews)} reviews, {len(plans)*189} choices. "
          f"Common-plan upper bounds {report['upper']['common']} of 567 at {COSTS} columns.")


def ids(field):
    values = [int(v) for v in field.split('|')] if field else []
    need(len(values) == len(set(values)), ('duplicate ID', field))
    return set(values)


def old_queue(panel, name, report):
    paid, single, reuse = [], 0, 0
    for history in panel.values():
        queue = [r for r in history.values() if r['queue_' + name] == '1']
        need(len(queue) == 4, name)
        addresses = {int(r['first_' + name]) for r in queue}
        paid.append(len(addresses))
        single += sum(int(r['first_' + name]) in r['proof'] for r in queue)
        reuse += sum(bool(addresses & r['proof']) for r in history.values())
    check(report, name, requests=92, paid=sum(paid), per_history=paid, single_hits=single, reuse_hits=reuse)


def bins_for(row):
    if not row['proof']:
        return [{'FREE': 'free', 'CONTACT': 'contact', 'BLOCK': 'missing'}[row['truth']]]
    a = int(row['action'])
    bins = ['witnessed', 'slots' + row['slots'], 'train_direction' if row['train_direction'] == '1'
            else 'excluded_direction', 'original' if a == 0 else 'mirrored' if a >= 6 else 'other']
    if row['queue_H'] == '0':
        bins.append('outside_H')
    if float(row['p_H']) >= .5:
        bins.append('high_H')
    else:
        bins.append('low_H')
        if float(row['p_geo']) < .5:
            bins.append('low_both')
            if row['queue_H'] == row['queue_geo'] == '0':
                bins.append('low_both_outside')
    return bins


def share_arm(panel, tickets, arm, summaries):
    checks, hits = Counter(), set()
    for step in range(1, 9):
        for i, history in panel.items():
            row = tickets[i, arm, step]
            address = int(row['address'])
            slot, tile = divmod(address, 390)
            check(row, (i, arm, step), slot=str(slot), row=str(tile//26), column=str(tile%26),
                  group=history[0]['group'])
            mapped = ids(row['mapped'])
            need(0 <= slot < int(history[0]['slots']) and mapped and mapped <= history.keys(), (i, arm, step))
            if arm.endswith('single'):
                reuse = tickets[i, arm.removesuffix('single') + 'reuse', step]
                check(reuse, (i, arm, step), address=row['address'], sponsor=row['sponsor'])
                need(mapped == {int(row['sponsor'])} and mapped <= ids(reuse['mapped']), (i, arm, step))
            positive = {a for a, r in history.items() if address in r['proof']}
            if arm.endswith('single'):
                positive &= mapped
            new = {a for a in positive if (i, a) not in hits}
            need(positive <= mapped and positive == ids(row['positive']) and new == ids(row['new']),
                 (i, arm, step))
            checks.update((i, a) for a in mapped)
            hits.update((i, a) for a in new)
            need(new == {a for a, r in history.items() if int(r[arm]) == step}, (i, arm, step, 'first hits'))
        if step in BUDGETS:
            table = summaries[str(step)][arm]
            check(table, (arm, step), paid=step*23, checks=sum(checks.values()), hits=len(hits),
                  histories=len({i for i, _ in hits}), groups=len({panel[i][a]['group'] for i, a in hits}))
            counts = defaultdict(Counter)
            for i, history in panel.items():
                for a, r in history.items():
                    n = checks[i, a]
                    for label in r['bins']:
                        counts[label].update(total=1, touched=int(n > 0), checks=n, hits=int((i, a) in hits))
            need(counts == table['counts'], (arm, step, 'strata'))


def oracle(panel, report):
    """Enumerate attainable unions of proxy hits, dropping dominated addresses."""
    totals = Counter()
    for i, hist in panel.items():
        masks = defaultdict(int)
        for action, row in hist.items():
            for address in row['proof']:
                masks[address] |= 1 << action
        unique = set(masks.values())
        options = {a for a in unique if not any(a != b and a | b == b for b in unique)}
        unions = {0}
        for step in range(1, 9):
            unions |= {u | a for u in unions for a in options}
            if step in BUDGETS:
                upper = max(map(int.bit_count, unions))
                row = report['oracle_by_history'][i][str(step)]
                selected = row['addresses']
                reached = {a for a, r in hist.items() if r['proof'].intersection(selected)}
                need(len(set(selected)) == len(selected) <= step and len(reached) == upper == row['hits'],
                     (i, step))
                totals[str(step)] += upper
    need(totals == report['oracle_hits'], 'E3 maximum union')


def share():
    report = read('e68share1.json')
    arms = set(report['arms'])
    need(len(arms) == 18 and set(report['results']) == set(SEEDS), 'E3 roster')
    check(read('e68share1.config.json'), 'E3 config', arms=report['arms'], primary=4,
          budgets=list(BUDGETS), seeds=list(map(int, SEEDS)), shortlist=96)
    panels = {seed: {i: {} for i in range(23)} for seed in SEEDS}
    reference = {}
    for row in rows('e68share1.share_actions.csv'):
        seed, i, a = row['seed'], int(row['history']), int(row['action'])
        hist = panels[seed][i]
        need(a not in hist and a in range(34) and a != 1, (seed, i, a))
        static = tuple(row[f] for f in ('group', 'slots', 'truth', 'eligible', 'proof_ids',
                                        'train_direction'))
        need(reference.setdefault((i, a), static) == static, (i, a))
        proof = row['proof'] = ids(row['proof_ids'])
        need(0 < int(row['eligible']) <= 96 and len(proof) <= int(row['eligible'])
             and int(row['any_support']) == bool(proof) and (not proof or row['truth'] == 'BLOCK')
             and all(0 <= addr < int(row['slots'])*390 for addr in proof)
             and all(0 <= int(row[arm]) <= 8 for arm in arms), (seed, i, a))
        row['bins'] = bins_for(row)
        hist[a] = row

    tickets = {seed: {} for seed in SEEDS}
    paid = set()
    for row in rows('e68share1.share_reads.csv'):
        seed, i, arm, step = row['seed'], int(row['history']), row['arm'], int(row['step'])
        payment = seed, i, arm, int(row['address'])
        need(arm in arms and 0 <= i < 23 and 1 <= step <= 8 and (i, arm, step) not in tickets[seed]
             and payment not in paid, (seed, i, arm, step))
        paid.add(payment)
        tickets[seed][i, arm, step] = row
    for seed, panel in panels.items():
        actions = [r for history in panel.values() for r in history.values()]
        classes = Counter(r['bins'][0] for r in actions)
        need(classes == dict(witnessed=105, missing=34, free=617, contact=3), (seed, classes))
        check(report['panel'], seed, **classes, actions=len(actions), histories=len(panel),
              groups=len({r['group'] for r in actions}), addresses=sum(int(r['eligible']) for r in actions),
              positive_replies=sum(len(r['proof']) for r in actions))
        results = report['results'][seed]
        for name in ('H', 'geo'):
            old_queue(panel, name, results['old_queue'][name])
        for arm in sorted(arms):
            share_arm(panel, tickets[seed], arm, results['budgets'])
    oracle(panels[SEEDS[0]], report)
    upper = [report['oracle_hits'][str(b)] for b in BUDGETS]
    print(f"E3 verified {len(reference)} actions per seed, {len(paid)} paid reads across all arms "
          f"and seeds. Proxy hit upper bounds {upper} of 105 at {BUDGETS} reads.")


def main():
    receipts()
    future(*live())
    share()


if __name__ == '__main__':
    main()
