"""Within-seed worst optimistic error and free-state byte comparisons."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

P = 'PENETRATION'


def metrics(data):
    unsafe = [r for r in data if r['truth'] == P]
    safe = [r for r in data if r['truth'] != P]
    contacts = [r for r in safe if r['truth'] == 'CONTACT']
    eligible = [r for r in unsafe if r['reference'] == P]
    leaks = [r for r in unsafe if r['decision'] == 'PASS']
    diff = [float(r['gap'])-float(r['ref_gap']) for r in data]

    def endpoints(rows):
        return len({(r['seed'],r['world'],r['panel'],r['endpoint']) for r in rows})

    return dict(hazards=len(unsafe), eligible=len(eligible),
                ref_leak=sum(r['ref_decision'] == 'PASS' for r in unsafe),
                lost=sum(r['physical'] != P for r in eligible), leak=len(leaks),
                defer=sum(r['decision'] == 'UNKNOWN' for r in unsafe),
                endpoints=endpoints(unsafe), leaked_endpoints=endpoints(leaks),
                safe=len(safe), blocked=sum(r['decision'] != 'PASS' for r in safe),
                false_reject=sum(r['decision'] == 'REJECT' for r in safe),
                contacts=len(contacts), contact_detect=sum(r['physical']=='CONTACT' for r in contacts),
                contact_pass=sum(r['decision']=='PASS' for r in contacts),
                over=max(0., max(diff)), under=max(0., -min(diff)),
                mae=float(np.mean([abs(float(r['gap'])-float(r['true_gap'])) for r in data])))


def summarize(root):
    config = json.loads((root/'config.json').read_text())
    seeds = config['seeds']
    with (root/'results.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (root/'events.csv').open() as f:
        events = list(csv.DictReader(f))
    for group, key, n in [(rows,'cid',3840),(events,'tick',6720)]:
        assert len({tuple(r[k] for k in ('seed','panel','world','arm',key)) for r in group}) == len(group) == n
    stats = {}
    for arm in config['arms']:
        data = [r for r in rows if r['arm']==arm]
        log = [e for e in events if e['arm']==arm]
        assert len(log)==672 and len(data)==384
        per_seed = [metrics([r for r in data if int(r['seed'])==s]) for s in seeds]
        errors = [x['over']*1000 for x in per_seed]
        free = [sum(int(e['free_bytes']) for e in log if int(e['seed'])==s)/56 for s in seeds]
        costs = dict(updates=sum(int(e['update_ns']) for e in log)/48e6,
                     batch=sum(int(r['batch_ns']) for r in data if r['cid']=='short')/48e6)
        result = dict(all=metrics(data), worst_mm=errors, mean_max_mm=float(np.mean(errors)),
                      free=free, mean_free=float(np.mean(free)), costs_ms=costs,
                      by_layout=per_seed, cap_free=sum(int(e['cap_free']) for e in log),
                      ranges={k: np.percentile([int(e[k]) for e in log],[0,50,100]).tolist()
                              for k in ('slots','surface','payload','free_bytes','sources')})
        for panel in ('tall','rail'):
            result[panel] = metrics([r for r in data if r['panel']==panel])
        stats[arm] = result
    draws = np.random.default_rng(21502).integers(12, size=(5000,12))

    def compare(a, b, key):
        x, y = stats[a]['all'], stats[b]['all']
        nonworse = (x['leak']<=y['leak'] and x['blocked']<=y['blocked']
                    and x['contact_pass']>=y['contact_pass'])
        diff = np.subtract(stats[a][key],stats[b][key])
        low, high = np.percentile(diff[draws].mean(axis=1),[2.5,97.5])
        return dict(mean=float(diff.mean()), lo=float(low), hi=float(high), nonworse=nonworse,
                    passes=bool(high<0 and (key=='free' or nonworse)))

    tests = {a+'-'+b: compare(a,b,'worst_mm') for a,b in
             [('one','xy'),('one','column'),('one','symmetric'),('one96','xy96'),('pose','one')]}
    storage = {k: compare('pose',k,'free') for k in ('one','zip','sparse')}
    return dict(arms=stats, error_tests=tests, storage=storage)


if __name__ == '__main__':
    directory = Path(sys.argv[1])
    with (directory/'summary.json').open('x') as f:
        json.dump(summarize(directory),f,indent=2,allow_nan=False)
