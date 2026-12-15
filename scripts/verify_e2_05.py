"""Public CSV and hash verification. Does not replace full local raw-data admission."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    'W1': ('outputs/E2_05_W1/run_20261215_144554_071471', '8b2a7a7c94dd95a606c532a87beccedc7a6bfeb9ad0f4724edc1dc4e1659b7c4', 24960),
    'K1': ('outputs/E2_05_K1/run_20261215_150259_748228', '4e75d1303a51ef47a47bc3f1caa9ee56cb58ad841de12f40e306c73e1dd8e157', 74880),
    'G1': ('outputs/E2_05_G1/run_20261215_151418_166003', '72791846f0677ceaa898010e6563be9f8e4fcd992aa2f3058f8f78ac48e018b6', 131040),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strict_win(cases, challenger, reference, experiment):
    improvements = harms = stops = listed = opened = 0
    rank = {'REJECT': 0, 'UNKNOWN': 1, 'PASS': 2}
    for (_, _, _, suggested, gap), actions in cases.items():
        x, y = rank[actions[challenger]], rank[actions[reference]]
        if gap < -.001:
            if experiment == 'W1':
                improvements += gap < -.005 and x == 0 and y > 0
                harms += x > y
            else:
                improvements += gap < -.005 and not suggested and x < 2 and y == 2
                harms += x == 2 and y < 2
        else:
            stops += x < 2 and y == 2
            listed += suggested and x < 2 and y == 2
            opened += x == 2 and y < 2
    if experiment == 'G1':
        return harms == 0 and opened - stops >= 2
    if experiment == 'K1':
        return improvements > 0 and harms == 0 and stops <= 2 and listed == 0
    return improvements > 0 and harms == stops == 0


def verify(tag, spec):
    relative, snapshot, n = spec
    d = ROOT / relative
    require(sha(d/'snapshot_manifest.json') == snapshot, 'snapshot hash')
    manifest = json.loads((d/'snapshot_manifest.json').read_bytes())
    for name in ['results.csv', 'execution.csv', 'clusters.csv', 'input_manifest.json',
                 'report.md', 'metrics.json', 'checks.json']:
        require(sha(d/name) == manifest['files'][name], name)
    metrics = json.loads((d/'metrics.json').read_bytes())
    cases, measured = defaultdict(lambda: defaultdict(dict)), defaultdict(Counter)
    with (d/'results.csv').open() as f:
        count = 0
        for r in csv.DictReader(f):
            count += 1
            seed, p = int(r['seed']), r['policy']
            gap = float(r['reference'])
            danger = gap < -.001
            require(danger == (r['truth']=='PENETRATION'), 'reference')
            group = p if tag=='W1' else '-'.join((p,r['t'],r['offered']))
            c = measured[group]
            c['n'] += 1
            c['danger'] += danger
            c['safe'] += not danger
            c['unknown'] += r['decision']=='UNKNOWN'
            c['passed'] += r['decision']=='PASS'
            c['leak'] += danger and r['decision']=='PASS'
            c['false_stop'] += not danger and r['decision']!='PASS'
            if r.get('t','15')=='15':
                k = (r['episode'], r.get('hint'), r['angle'], r.get('offered')=='True', gap)
                require(p not in cases[seed][k], 'duplicate')
                cases[seed][k][p] = r['decision']
    require(count == n and len(cases)==60, 'row or layout count')
    targets = metrics['policies' if tag=='W1' else 'groups']
    require(targets.keys()==measured.keys(), 'groups')
    for group, c in measured.items():
        require(all(targets[group][k]==v for k,v in c.items()), group)
    results, triple = Counter(), Counter()
    for seed, data in cases.items():
        require(len(data)==(52 if tag=='W1' else 156), str(seed))
        if tag == 'W1':
            results['W1'] += all(strict_win(data,'EXIT',b,tag) for b in ['PATH','EDGE','FLIP'])
        elif tag == 'K1':
            for h,p in [('K_CLEAR','CLEAR'),('K_INDEX','NEAR_INDEX')]:
                results[h] += strict_win(data,p,'A16',tag)
        else:
            results['G1'] += all(strict_win(data,'BOTH',b,tag) for b in ['UNION','PREVIOUS'])
            for (_,_,_,suggested,gap), a in data.items():
                if suggested:
                    triple['listed'] += 1
                    triple['listed_different'] += a['BOTH'] != a['UNION']
                if a['BOTH']=='PASS' and a['UNION']!='PASS' and a['PREVIOUS']!='PASS':
                    triple['unique_danger' if gap < -.001 else 'unique_safe'] += 1
    require(all(metrics['hypotheses'][k]['hits']==v for k,v in results.items()),'events')
    print(tag, count, 'rows, layout events', dict(results), 'of 60', dict(triple) if triple else '')


if __name__ == '__main__':
    for name, pin in PINS.items():
        verify(name, pin)
