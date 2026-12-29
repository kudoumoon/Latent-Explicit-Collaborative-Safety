"""Check E4.68-D public receipts, exchanges, V11 requery and dynamic review.

Python 3.10+, standard library. Run from anywhere in a checkout. D1/D2 scores
are covered separately by verify_decisions.py. The private depth bank, stopped
trajectories, unqueried address labels and training inputs are not regenerated.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
CODE = REPO / 'experiments/E4_68D_update'
DANGER = 'PENETRATION'
SEEDS = (2401, 6801, 6802)
ANCHORS = ('H', 'geo')
ARMS = ('pair', 'blind', 'pairGeo', 'pairSpace', 'static', 'H', 'geo', 'same', 'other', 'complement')
TILES = 15 * 26
EVENTS = ('missing', 'occluded', 'same', 'refuted')
MODES = dict(spread16=16, near16=16, spread64=64, near64=64, all416=416)


def need(ok, tag):
    if not ok:
        raise ValueError(tag)


def check(data, tag, **expected):
    for key, value in expected.items():
        actual = data[key]
        if isinstance(value, float):
            need(math.isclose(actual, value, abs_tol=1e-12, rel_tol=1e-10),
                 (tag, key, actual, value))
        else:
            need(actual == value, (tag, key, actual, value))


def read(name):
    return json.loads((ROOT / name).read_bytes())


def rows(name):
    path = ROOT / name
    with path.open(newline='', encoding='utf-8') as stream:
        yield from csv.DictReader(stream, delimiter='\t' if path.suffix == '.tsv' else ',')


def grouped(name, *keys):
    groups = defaultdict(list)
    for r in rows(name):
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def verify_file(path, pin, exported_csv=False):
    blob = path.read_bytes()
    if exported_csv:
        # The public file uses LF. Some original csv.writer receipts used CRLF.
        need(b'\r' not in blob, path)
        if hashlib.sha256(blob).hexdigest() != pin:
            blob = blob.replace(b'\n', b'\r\n')
    need(hashlib.sha256(blob).hexdigest() == pin, path)


def command_inputs(cmd, done):
    """Bind training seeds, arm lists and consumed checkpoints to the public command."""
    args = cmd['arguments'].split()
    need(args[0] == 'OUT', cmd['task'])
    if 'fits' in done:
        arms = [] if cmd['module'] == 'interaction' else done['arms']
        need(args[6:] == [done['teacher'], str(done['seed']), *arms], cmd['task'])
    if 'models' in done:
        sources = set()
        for source, pin in zip(args[6::2], args[7::2], strict=True):
            if '/' in source:
                stage, job = source.split('/')
                need(stage in ('B', 'C'), source)
                folder = ROOT.parent / ('E4_68'+stage)
            else:
                folder, job = ROOT, source
            verify_file(folder / (job+'.receipt.json'), pin)
            sources.add(pin)
        need(set(done['models'].values()) <= sources, cmd['task'])


def receipts():
    paths = set()
    for line in (ROOT / 'public.sha256').read_text(encoding='utf-8').splitlines():
        pin, name = line.split('  ', 1)
        path = REPO / name
        need(path not in paths and path.resolve().is_relative_to(REPO), name)
        paths.add(path)
        verify_file(path, pin)
    need(all(f in paths for f in ROOT.iterdir() if f.is_file() and f.name != 'public.sha256'),
         'manifest coverage')
    runs, commands = list(rows('runs.csv')), list(rows('commands.tsv'))
    pins = {r['task']: r['receipt'] for r in runs}
    need(len(pins) == len(runs) == len({r['run'] for r in runs}) and
         list(pins) == [r['task'] for r in commands], 'job, run and command roster')
    aliases = dict(summary='.json', fits='.train.json', training='.train.json',
                   seal='.seal.json', config='.config.json')
    expected = set()
    fitted = {}
    for r, cmd in zip(runs, commands, strict=True):
        job, pin, module = r['task'], r['receipt'], cmd['module']
        need(r['start_utc'] <= r['end_utc'] and cmd['arguments'], job)
        if not pin:
            need(r['exit'] != '0' or module == 'test', job)
            continue
        expected.add(job+'.receipt.json')
        verify_file(ROOT / (job+'.receipt.json'), pin)
        done = read(job+'.receipt.json')
        verify_file(CODE / (module+'.py'), done['script'])
        command_inputs(cmd, done)
        for key, suffix in aliases.items():
            if key in done:
                expected.add(job+suffix)
                verify_file(ROOT / (job+suffix), done[key])
        for name, digest in done.get('files', {}).items():
            if name.endswith('.csv') or name in ('paid.json', 'queues.json', 'requests.jsonl'):
                filename = job+'.'+name
            elif name.removesuffix('.json') in aliases:
                filename = job+aliases[name.removesuffix('.json')]
            else:
                continue  # Private arrays are not in the public checkout.
            expected.add(filename)
            verify_file(ROOT / filename, digest, name.endswith('.csv'))
        if 'seal' in done:
            check(done, job, **read(job+'.seal.json'))
        if 'fits' in done:
            verify_file(ROOT.parent / 'E4_68C/c68prep1.receipt.json', done['teacher'])
            check(done, job, epochs=24)
            traces = read(job+'.train.json')
            need(len(traces) == 6*len(done['arms']), job)
            for arm in done['arms']:
                model = arm+str(done['seed'])
                need(model not in fitted, model)
                fitted[model] = pin
                for fold in range(6):
                    trace = traces[arm+str(fold)]
                    check(trace, model, held=list(range(fold*28, fold*28+28)))
                    need(len(trace['losses']) == 24 and all(map(math.isfinite, trace['losses'])),
                         (model, fold))
    need({f.name for f in ROOT.glob('d68*.*') if f.suffix in ('.json', '.csv', '.jsonl')}
         == expected, 'receipt and export roster')
    evaluation = read('d68eval1.receipt.json')
    verify_file(CODE / 'paid.py', evaluation['paid'])
    need('paid.json' in evaluation['files'] and fitted, 'C5 paid study and fits')
    check(evaluation['models'], 'C5 model pins', **fitted)
    check(fitted, 'C5 probe pins', **read('d68probe1.receipt.json')['models'])
    check(evaluation['models'], 'C5 memory pins', **read('d68memory1.receipt.json')['models'])
    print(len(runs), 'jobs. Nonzero exits:', [r['task'] for r in runs if r['exit'] != '0'])


def action(r):
    return int(r['history']), int(r['side']), int(r['prefix'])


def exchanges():
    report = read('d68probe1.json')
    modes = ('whole', 'group', 'rest', 'common', 'difference', 'peak')
    models = {a+str(seed) for a in ('mean', 'relation', 'unpaired') for seed in range(6801, 6804)}
    cases = grouped('d68probe1.exchanges.csv', 'model', 'mode')
    need(set(cases) == {(m, k) for m in models for k in modes} and
         report['models'].keys() == read('d68probe1.receipt.json')['models'].keys() == models,
         'C5 probe coverage')
    risk = defaultdict(dict)
    truth = {}
    for r in rows('d68eval1.actions.csv'):
        if r['model'] in models:
            u = action(r)
            need(truth.setdefault(u, r['truth']) == r['truth'], u)
            risk[r['model']][u] = float(r['risk'])
    pairs = []
    for u in sorted(truth):
        i, s, j = u
        anchor = i-i%7, s, j
        if (truth[u] == DANGER) != (truth[anchor] == DANGER):
            pairs.append((u, anchor) if truth[u] == DANGER else (anchor, u))
    need(len(truth) == 1008 and len(pairs) == 96, 'C5 event pairs')
    sites = {}
    for model in models:
        totals = defaultdict(lambda: [0, 0, 0, 0])
        for mode in modes:
            for n, (r, (u, v)) in enumerate(zip(cases[model, mode], pairs, strict=True)):
                tag = model, mode, n
                event = 'move' if u[0] % 7 else 'remove'
                check(r, tag, pair=str(n), other=str(v[0]), normal=truth[v], event=event)
                need(action(r) == u and r['sites'] and sites.setdefault(n, r['sites']) == r['sites'], tag)
                a, b, x, y = (float(r[k]) for k in ('before', 'control', 'after', 'reverse'))
                need(all(map(math.isfinite, (a, b, x, y))), tag)
                for z, key in [(a, u), (b, v)]:
                    need(math.isclose(1/(1+math.exp(-z)), risk[model][key],
                                      abs_tol=1e-10, rel_tol=1e-8), tag)
                crossed = x < 0 <= y
                counts = totals[mode+'_'+event+str(u[2])]
                counts[0] += 1
                counts[1] += crossed
                counts[2] += x < a and y > b
                counts[3] += crossed and b < 0 <= a
        need(totals == report['models'][model], model)


def confusion(truth, states):
    counts = Counter(truth[u]+'_'+states[u] for u in truth)
    table = {a+'_'+b: counts[a+'_'+b] for a in ('FREE', 'CONTACT', DANGER)
             for b in ('PASS', 'REJECT', 'UNKNOWN')}
    need(sum(table.values()) == 648, 'dynamic action count')
    return table


def review(scene, mode, truth, initial, block, summary):
    tag = scene, mode
    fresh, carry = dict(initial), dict(initial)
    gained = Counter()
    for r in block:
        u = action(r)
        check(r, (tag, u), truth=truth[u], cost=str(MODES[mode]))
        need(float(r['decision'])-float(r['acquired']) == .125 and
             0 < float(r['acquired']) < float(r['decision']) <= .75, (tag, u))
        n = int(r['old_points'])
        old = n > 0
        latest = r['retire_all'] == '1'
        need(sum(int(r[k]) for k in EVENTS) == n and r['nearest_event'] in EVENTS and
             old == (float(r['old_margin']) < 0) and
             (not old or int(r[r['nearest_event']]) > 0), (tag, u, 'old witness'))
        check(r, (tag, u), old=str(int(old)), keep=str(int(old or latest)),
              retire_local=str(int(latest or n > int(r['refuted']))))
        need((r['velocity'] == '') == (r['speed'] == '') and
             (r['suffix'] != '1' or truth[u] == DANGER), (tag, u))
        need(0 <= int(r['left_carry']) <= int(r['left']), (tag, u))
        for name, left, state in [('fresh', 'left', fresh), ('carry', 'left_carry', carry)]:
            choice = ('REJECT' if float(r['fresh_margin']) < 0 else
                      'UNKNOWN' if int(r[left]) else 'PASS')
            need(r[name] == choice, (tag, u, name))
            state[u] = choice
        need(r['ambiguous'] == '0' or (r['ambiguous'] == '1' and carry[u] == 'UNKNOWN'), (tag, u))
        if fresh[u] == 'UNKNOWN' and carry[u] == 'PASS':
            gained[u[0]//9] += 1
    for name, state in [('initial', initial), ('fresh', fresh), ('carry', carry)]:
        table = confusion(truth, state)
        need(not (table['PENETRATION_PASS'] or table['FREE_REJECT'] or table['CONTACT_REJECT']),
             (tag, name))
        check(summary, tag, **{name: table})
    check(summary, tag, gained=sum(gained.values()), gained_by_layout=[gained[i] for i in range(12)],
          start_columns=648*416, extra_columns=len(block)*MODES[mode])
    # Stopped trajectories are private. Only the reported lower bound is testable here.
    for name in ('fresh', 'carry'):
        minimum = summary[name+'_review_min_gap']
        need(math.isfinite(minimum) and minimum >= -.001, (tag, name, 'minimum gap'))
    danger = {action(r) for r in block if r['truth'] == DANGER}
    for key in ('old', 'keep', 'retire_local', 'retire_all', 'velocity'):
        alert = {action(r) for r in block if r[key] == '1'}
        absent = {action(r) for r in block if r[key] == ''}
        changed = dict(carry)
        for u in alert:
            if changed[u] == 'UNKNOWN':
                changed[u] = 'REJECT'
        check(summary['alarms'][key], (tag, key), correct=len(alert & danger), false=len(alert-danger),
              missed=len(danger-alert), unavailable=len(absent), unavailable_danger=len(danger & absent),
              hypothetical=confusion(truth, changed))
    for key in EVENTS:
        selected = [r for r in block if r['old'] == '1' and r['nearest_event'] == key]
        check(summary['old_anchor'][key], (tag, key), n=len(selected),
              at=sum(int(r['at']) for r in selected), suffix=sum(int(r['suffix']) for r in selected),
              danger=sum(r['truth'] == DANGER for r in selected),
              fresh_block=sum(r['fresh'] == 'REJECT' for r in selected),
              total_points=sum(int(r[key]) for r in block))


def dynamic():
    report = read('d68live1.json')
    scenes = ('fixed', 'inward', 'outward')
    actions = grouped('d68live1.actions.csv', 'scene')
    cases = grouped('d68live1.reviews.csv', 'scene', 'mode')
    need(set(actions) == {(s,) for s in scenes} and
         set(cases) == {(s, m) for s in scenes for m in MODES}, 'dynamic coverage')
    for p, r in zip(rows('d68live1.predictions.csv'), rows('d68live1.reviews.csv'), strict=True):
        check(r, ('sealed prediction', action(p)), **p)
    keys = [(i, s, j) for i in range(108) for s in range(2) for j in range(3)]
    initial = {action(r): r['initial'] for r in actions['fixed',]}
    pending = [u for u in keys if initial[u] == 'UNKNOWN']
    need(len(pending) == 189, 'dynamic review set')
    marks = defaultdict(set)
    plans = {}
    plan_fields = ('length', 'decision', 'acquired', 'nearest_col', 'nearest_depth',
                   'arrival', 'old_margin', 'bound_margin', 'old_points', 'needed', 'reachable')
    for scene in scenes:
        block = actions[scene,]
        need([action(r) for r in block] == keys, scene)
        truth = {}
        for r in block:
            u, gap = action(r), float(r['gap'])
            need(math.isfinite(gap), (scene, u))
            truth[u] = DANGER if gap < -.001 else 'FREE' if gap > .001 else 'CONTACT'
            check(r, (scene, u), truth=truth[u], initial=initial[u])
            marks[u].add(truth[u] == DANGER)
        summary = report['scenes'][scene]
        for key in ('v3', 'c17'):
            check(summary, scene, **{key: confusion(truth, {action(r): r[key] for r in block})})
        for mode in MODES:
            records = cases[scene, mode]
            need([action(r) for r in records] == pending, (scene, mode))
            for u, r in zip(pending, records, strict=True):
                prefix = tuple(r[k] for k in plan_fields)
                need(plans.setdefault(u, prefix) == prefix, ('shared prefix', scene, mode, u))
            review(scene, mode, truth, initial, records, summary[mode])
    flips = {u for u in keys if len(marks[u]) == 2}
    for group in actions.values():
        need(all(int(r['flip']) == (action(r) in flips) for r in group), 'flip labels')
    # Equality of the private measurements is represented by the published flag.
    ambiguous = {}
    for mode in MODES:
        matched = 0
        for records in zip(*(cases[s, mode] for s in scenes), strict=True):
            flagged = [r for r in records if r['ambiguous'] == '1']
            if flagged:
                labels = {r['truth'] == DANGER for r in flagged}
                observed = {k: v for k, v in flagged[0].items()
                            if k not in ('scene', 'truth', 'at', 'suffix')}
                need(len(labels) == 2, (mode, action(records[0])))
                for r in flagged[1:]:
                    check(r, ('ambiguous observations', mode, action(r)), **observed)
                matched += 1
        ambiguous[mode] = matched
    check(report, 'dynamic summary', actions=len(keys), histories=108, reviewed=len(pending),
          prefix_flips=len(flips), pending_flips=len(flips.intersection(pending)),
          indistinguishable_flips=ambiguous)


def paired(data, tag, eligible, ours, other, group):
    by_group = defaultdict(set)
    for i in eligible:
        by_group[group[i]].add(i)
    gain, loss = (ours-other) & eligible, (other-ours) & eligible
    counts = {g: [len(v), len(v & gain), len(v & loss)] for g, v in by_group.items()}
    rates = {g: (a-b)/n for g, (n, a, b) in counts.items()}
    check(data, tag, group_n_gain_loss=counts, gain=len(gain), loss=len(loss),
          macro_delta=fmean(rates.values()) if rates else None)
    leave = {g: fmean(x for k, x in rates.items() if k != g) for g in rates if len(rates) > 1}
    need(leave.keys() == data['leave_one_macro'].keys(), tag)
    check(data['leave_one_macro'], tag, **leave)


def scope_metrics(data, tag, block, scope, bins, first, paid, hits, same):
    spent = scope & paid
    residual = spent & bins['witnessed']
    check(data, tag, first_reads=len(scope), first_hits=len(scope & first), second_reads=len(spent),
          total_reads=len(scope)+len(spent), residual=len(residual),
          second_by_class={k: len(v & spent) for k, v in bins.items()})
    group = [r['group'] for r in block]
    for arm in ARMS:
        hit = hits[arm] & spent
        changed = sum(block[i][arm+'_id'] != block[i]['H_id'] for i in spent)
        check(data['arms'][arm], (tag, arm), extra=len(hit), total=len(scope & first)+len(hit),
              same_reads=len(spent & same[arm]), same_hits=len(hit & same[arm]), changed_vs_H=changed)
        if arm != 'pair':
            paired(data['pair_vs'][arm], (tag, arm), residual, hits['pair'], hits[arm], group)
    # Unread labels are private. Check the partition and lower bounds from actual hits.
    a, b, both = (data[k] for k in ('same_only', 'other_only', 'both'))
    same_seen = spent & set.union(*(hits[k] & same[k] for k in ARMS))
    other_seen = spent & set.union(*(hits[k] - same[k] for k in ARMS))
    need(min(a, b, both) >= 0 and a+b+both == len(residual) and
         len(same_seen) <= a+both and len(other_seen) <= b+both and
         len(same_seen & other_seen) <= both, (tag, 'slot coverage'))


def requery():
    config = read('d68query1.config.json')
    check(config, 'V11 configuration', seeds=list(SEEDS), arms=list(ARMS), anchors=list(ANCHORS),
          epochs=24, fits=['pair', 'blind', 'pairGeo'], budget=96, batch=4, actions=28*22)
    traces = read('d68query1.train.json')
    need(len(traces) == 9, 'V11 training runs')
    for seed in SEEDS:
        for fit in config['fits']:
            trace = traces[fit+str(seed)]['losses']
            need(len(trace) == 24 and all(len(v) == 4 and all(map(math.isfinite, v))
                                          and math.isclose(v[0], (v[1]+v[2])/2) for v in trace),
                 (fit, seed))
    prior = ROOT.parent / 'E4_68C'
    verify_file(prior / 'c68trans1.receipt.json', read('d68query1.receipt.json')['parent'])
    verify_file(prior / 'c68trans1.warnings.csv',
                read(prior / 'c68trans1.receipt.json')['files']['warnings.csv'], True)
    frozen = grouped(prior / 'c68trans1.warnings.csv', 'arm')
    report = read('d68query1.json')
    check(report, 'V11 methods', arms=list(ARMS))
    cases = grouped('d68query1.requery.csv', 'seed', 'anchor')
    need(set(cases) == {(str(s), a) for s in SEEDS for a in ANCHORS}, 'V11 coverage')
    keys = [(str(i), str(j)) for i in range(23) for j in range(34) if j != 1]
    active = set(range(len(keys)))
    bins = defaultdict(set)
    reference = frozen['H2401',]
    for i, r in enumerate(reference):
        label = r['truth'].lower()
        if label == 'block':
            label = 'witnessed' if r['any_support'] == '1' else 'missing'
        bins[label].add(i)
    counts = {k: len(v) for k, v in bins.items()}
    need(counts == dict(witnessed=105, missing=34, free=617, contact=3), 'V11 class counts')
    check(report['panel'], 'V11 panel', actions=len(active), histories=23,
          groups=len({r['group'] for r in reference}), **counts)
    danger = bins['witnessed'] | bins['missing']
    outcomes = {}
    for (seed, anchor), block in cases.items():
        key = anchor+seed
        data = report['results'][key]
        need([(r['history'], r['action']) for r in block] == keys, key)
        first, paid = set(), set()
        hits, same = ({arm: set() for arm in ARMS} for _ in range(2))
        for i, r in enumerate(block):
            tag = key, keys[i]
            old = frozen[key,][i]
            check(r, tag, first_id=old['first_id'], first_hit=old['first_proof'], count=old['sites'],
                  **{k: reference[i][k] for k in ('group', 'truth', 'any_support')})
            source, count, n, m = (int(r[k]) for k in ('first_id', 'count', 'same_count', 'other_count'))
            need(0 <= source < 7*TILES and min(n, m) >= 0 and n+m+1 == count <= 96, tag)
            if r['first_hit'] == '1':
                first.add(i)
            if i not in first and count > 1:
                paid.add(i)
            need(int(r['paid2']) == (i in paid) and
                 outcomes.setdefault((i, source), i in first) == (i in first), tag)
            for arm in ARMS:
                site, hit = int(r[arm+'_id']), int(r[arm+'_hit'])
                if i not in paid:
                    need((site, hit) == (-1, 0), (tag, arm))
                    continue
                kept = site//TILES == source//TILES
                need(0 <= site < 7*TILES and site != source and (n if kept else m) > 0 and
                     hit in (0, 1) and outcomes.setdefault((i, site), hit) == hit, (tag, arm))
                if kept:
                    same[arm].add(i)
                if hit:
                    hits[arm].add(i)
                if arm in ANCHORS:
                    original = int(frozen[arm+seed,][i]['first_id'])
                    need(original == source or site == original, (tag, arm, 'excluded first'))
            if i in paid:
                need((i in same['same']) == bool(n) and (i in same['other']) == (not m), tag)
        need(first <= bins['witnessed'] and set.union(*hits.values()) <= (paid & bins['witnessed']), key)
        scopes = {'all': active}
        for name in ANCHORS:
            p = [float(r['p_'+name]) for r in block]
            alert = {i for i in active if p[i] >= .5}
            queued = set()
            for start in range(0, len(block), 33):
                queued.update(sorted(range(start, start+33), key=p.__getitem__, reverse=True)[:4])
            scopes['queue_'+name] = queued
            for i, old in enumerate(frozen[name+seed,]):
                need((old['history'], old['action']) == keys[i] and 0 <= p[i] == float(old['p']) <= 1
                     and int(old['selected']) == int(block[i]['queue_'+name]) == (i in queued),
                     (key, name, i, 'frozen risk queue'))
            check(report['risk'][name+seed], (key, name),
                  alerts={k: len(v & alert) for k, v in bins.items()},
                  risk_brier=fmean((p[i]-(i in danger))**2 for i in active))
            missing = paid & alert & bins['missing']
            check(data['alarm_'+name], (key, name), missing_second=len(missing),
                  missing_second_outside_105=sum(block[i]['group'] != '105' for i in missing),
                  unalerted_extra=[len(hits[k]-alert) for k in ARMS])
        for name, scope in scopes.items():
            scope_metrics(data[name], (key, name), block, scope, bins, first, paid, hits, same)


def main():
    receipts()
    exchanges()
    requery()
    dynamic()
    print('OK. E4.68-D public hashes, C5 exchanges, V11 second reads and dynamic review.')


if __name__ == '__main__':
    main()
