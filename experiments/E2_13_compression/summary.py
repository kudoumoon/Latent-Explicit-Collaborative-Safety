"""Keep instantaneous, offline and cumulative reference comparisons separate."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import sys
import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def group(r):
    return tuple(r[k] for k in ('budget', 'panel', 'arm', 'mode'))


def summarize(root):
    by = defaultdict(dict)
    events = defaultdict(list)
    for e in read(root / 'events.csv'):
        events[group(e)].append(e)
        assert int(e['payload']) <= int(e['limit'])
    for r in read(root / 'results.csv'):
        key = r['seed'], r['world'], r['cid']
        g = group(r) + (r['stage'],)
        assert key not in by[g]
        by[g][key] = r
    assert len(by) == 72 and len(events) == 36
    rows = []
    for g, records in sorted(by.items()):
        e = events[g[:4]]
        assert len(records) == 168 and len(e) == (144 if g[1] == 'far' else 72)
        a = list(records.values())
        pairs = [r for r in a if r['truth'] == 'PENETRATION']
        assert len(pairs) == 24
        paired = sum(r['decision'] == 'REJECT' and
                     records[r['seed'], 'open', r['cid']]['decision'] == 'PASS' for r in pairs)
        current = [r for r in e if g[-1] == 'terminal' or r['tick'] == '0']
        result = dict(zip(('budget', 'panel', 'arm', 'mode', 'stage'), g))
        result.update(paired=paired, violations=sum(int(r['violation']) for r in a),
                      unsafe_pass=sum(r['decision'] == 'PASS' for r in pairs),
                      safe_stop=sum(r['truth'] != 'PENETRATION' and r['decision'] != 'PASS' for r in a),
                      withdrawn=sum(int(r['withdrawn']) for r in current),
                      payload_max=max(int(r['payload']) for r in current),
                      work_max=max(int(r['work_payload']) for r in current))
        for field in ('before', 'shadow'):
            for status in ('REJECT', 'UNKNOWN'):
                result[field + '_' + status + '_PASS'] = sum(
                    r[field] == status and r['decision'] == 'PASS' for r in a)
        for k in ('truth', 'physical'):
            matrix = Counter((r['truth'], r['decision' if k == 'truth' else k]) for r in a)
            for t in ('FREE', 'CONTACT', 'PENETRATION'):
                for v in (('PASS', 'REJECT', 'UNKNOWN') if k == 'truth' else
                          ('FREE', 'CONTACT', 'PENETRATION', '')):
                    result[t + '_' + (v or 'NA')] = matrix[t, v]
        for field, source in [('time_ns', current), ('query_ns', a)]:
            for q in (50, 95):
                result[field + str(q)] = int(np.percentile([int(r[field]) for r in source], q))
        rows.append(result)
    with (root / 'comparison.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('groups', len(rows), 'queries', sum(map(len, by.values())), 'updates', sum(map(len, events.values())))


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
