"""Recount fixed decision streams. No fitting, policy selection or environment steps."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from .paired import score

DOCS = Path(__file__).resolve().parents[2]/'docs'/'goal'
HASHES = {
    'C/c68eval1.actions.csv': '253db6aec9483f77c414c6d25746392b6dfa25945eb134590c909627a3c57220',
    'C/c68dispatch1.dispatch_requests.csv': 'c284039fc15b59cf20e8285a982f85d9cc5aa440978d7bbad423213c82283f6f',
    'C/gates.csv': '6835da6fdc08d781d373dd0dc788e072ab901c40a0ce8600080aa6888abe6bd7',
    'D/d68live1.actions.csv': 'c91d868858d19536e3098c9e6e68f070821b46c9f610e6a94a32bc85916c1883',
    'D/d68live1.reviews.csv': '6e168a8f3822c577f299131e06655bd50c2254e2f549cfddcbbe3ab8aab2e83d',
}
ACTIONS = 'e1697f706b70ec857630c7d04bb4af37e84c64e39fc22274508242e183baff15'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(path, checksum):
    require(sha256(path.read_bytes()).hexdigest() == checksum, path.name)
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read(key):
    return rows(DOCS/('E4_68'+key), HASHES[key])


def key(r):
    return tuple(int(r[k]) for k in ('history', 'side', 'prefix'))


def identity(k, stride):
    h, side, length = k
    return dict(group=h//stride, history=h, action=3*side+length)


def compare(ref, before, after, cap, unit):
    return score(ref, before, after, stage='decision', scope='action', budget=cap,
                 unit=unit)['decision']


def static():
    """One command per request. Reconstruct published p-or-q and p-or-segment gates."""
    c = read('C/c68eval1.actions.csv')
    ref = {key(r): (r['truth'], r['V3']) for r in c if r['model'] == 'split6801'}
    require(len(ref) == 1008 and Counter(ref.values()) == {
        ('PENETRATION', 'PASS'): 28, ('PENETRATION', 'REJECT'): 368,
        ('FREE', 'PASS'): 568, ('CONTACT', 'PASS'): 44}, 'C5')
    all_models = sorted({r['model'] for r in c})
    signals = {(r['model'], key(r)): r for r in read('C/gates.csv')}
    first = {(r['model'], key(r)): r for r in read('C/c68dispatch1.dispatch_requests.csv')
             if r['stage'] == 'self'}
    require(len(all_models) == 36 and len(signals) == 36*640
            and len(first) == 36*1008, 'roster')
    refs = [dict(**identity(k, 28), status=truth) for k, (truth, _) in ref.items()]
    results = {}
    for model in all_models:
        old, new = [], []
        for k, (truth, base) in ref.items():
            request = first[model, k]
            require((truth, base) == (request['truth'], request['V3']), 'request label')
            permit = base == 'PASS'
            buy_q = buy_s = False
            if permit:
                signal = signals[model, k]
                high = float(request['p']) >= .5
                require(int(signal['p']) == high, 'alarm')
                buy_q = high or float(request['q']) >= .5
                buy_s = high or bool(int(signal['source']))
                if buy_q:
                    require(int(request['count1']) == int(signal['count']), 'common response')
            for target, paid in ((old, buy_q), (new, buy_s)):
                reject = paid and int(signals[model, k]['count']) > 0
                target.append(dict(**identity(k, 28), cost=int(paid),
                                   decision='REJECT' if reject else base))
        decision = compare(refs, old, new, 1, 'frame8_patch_32x32')
        table = decision['overall']
        results[model] = dict(q=table['baseline'], segment=table['candidate'],
                              fixed=table['fixed'], introduced=table['introduced'],
                              family_delta=[r['candidate']['cost']-r['baseline']['cost']
                                            for r in decision['groups']])
    return results


def dynamic():
    """Recover paid-receipt deltas on each alternative future, not independent trials."""
    all_refs = read('D/d68live1.actions.csv')
    reviews = read('D/d68live1.reviews.csv')
    results = {}
    for scene in ('fixed', 'inward', 'outward'):
        panel = {key(r): r for r in all_refs if r['scene'] == scene}
        ledger = {(key(r), r['mode']): r for r in reviews if r['scene'] == scene}
        require(len(panel) == 648 and len(ledger) == 189*5, 'D4 panel')
        refs, fresh, carry, spread, full = [], [], [], [], []
        for k, r in panel.items():
            ident = identity(k, 9)
            refs.append(dict(**ident, status=r['truth']))
            for out, strategy, cost, use in ((fresh, 'near64', 64, False),
                                             (carry, 'near64', 64, True),
                                             (spread, 'spread64', 64, True),
                                             (full, 'all416', 416, True)):
                state, paid = r['initial'], 0
                if state == 'UNKNOWN':
                    row = ledger[k, strategy]
                    paid = int(row['cost'])
                    require(paid == cost and r['truth'] == row['truth']
                            and float(row['decision']) - float(row['acquired']) == .125,
                            'receipt timing')
                    pending = int(row['left_carry' if use else 'left'])
                    state = ('REJECT' if float(row['fresh_margin']) < 0 else
                             'UNKNOWN' if pending else 'PASS')
                    require(state == row['carry' if use else 'fresh'], 'decision replay')
                out.append(dict(**ident, cost=paid, decision=state))
        current = {}
        for name, baseline, cap in (('memory', fresh, 64), ('address', spread, 64),
                                    ('larger_pool', full, 416)):
            report = compare(refs, baseline, carry, cap, 'extra_column')
            current[name] = report['overall']
            current[name]['layout_pass_change'] = [
                r['candidate']['legal_passes'] - r['baseline']['legal_passes']
                for r in report['groups']]
        results[scene] = current
    return results


def private(path):
    raw = rows(path, ACTIONS)
    index = {(int(r['h']), int(r['a'])): r for r in raw}
    require(len(index) == len(raw) == 1326, 'private table')
    arms = ['g4', 'free', 'static_free', 'before', 'measured', 'center_velocity', 'flags']
    truth, preds = [], {a: [] for a in arms}
    histogram, crossing = Counter(), []
    for h in range(39):
        for a in range(34):
            k = dict(group=h//3, history=h, action=a)
            row = index[h, a]
            label = 'PENETRATION' if int(row['y']) else 'CONTACT' if int(row['contact']) else 'FREE'
            truth.append(dict(**k, status=label))
            varying = len({index[i, a]['y'] for i in range(h//3*3, h//3*3+3)}) > 1
            gap = not int(row['center']) and not int(row['hit'])
            for name in arms:
                alarm = float(row[name]) >= .5
                cost = 0 if name in ('g4', 'free', 'static_free', 'before') else 4
                preds[name].append(dict(**k, cost=cost, alert=alarm))
                if label == 'PENETRATION':
                    histogram[name, row['kind'], gap, varying, alarm] += 1
            if (float(row['g4']) >= .5) != (float(row['free']) >= .5):
                crossing.append(dict(**k, status=label, varying=varying, gap=gap,
                                     kind=int(row['kind']), g4=float(row['g4']),
                                     free=float(row['free']), measured=float(row['measured'])))
    result = {}
    for baseline, candidate in (('g4', 'free'), ('free', 'measured'),
                                ('static_free', 'free'), ('center_velocity', 'measured')):
        r = score(truth, preds[baseline], preds[candidate], stage='alert',
                  budget=4, scope='history', unit='three_frame_patch')['alert']
        result[baseline+'_to_'+candidate] = dict(overall=r['overall'], by_parent=[
            [q['group'], q['candidate']['missed_alerts'] - q['baseline']['missed_alerts'],
             q['candidate']['free_false_alerts'] - q['baseline']['free_false_alerts']]
            for q in r['groups']])
    return dict(transitions=result, danger_histogram=[[*k, v] for k, v in sorted(histogram.items())],
                changed=crossing)


def main(out, judge):
    result = dict(hashes=HASHES, actions=ACTIONS, static=static(), dynamic=dynamic(),
                  warnings=private(judge/'actions.csv'), execution=None)
    with (out/'done.json').open('x') as fp:
        json.dump(result, fp, allow_nan=False, indent=2)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
