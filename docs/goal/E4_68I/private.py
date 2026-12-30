"""Cross-join private backups and recompute counts without exporting individual rows."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import require, read, verify


def audit(base):
    verify()

    def directory(name):
        return base/('i68'+name)/'files'

    for job, r in read('runs').items():
        folder = base/job/'files'
        require({p.name for p in folder.iterdir()} == set(r['hashes']), job)
        for name, value in r['hashes'].items():
            require(sha256((folder/name).read_bytes()).hexdigest() == value, (job, name))

    def ledger(job, name='actions.csv'):
        with (directory(job)/name).open() as fp:
            return list(csv.DictReader(fp))

    def lookup(rows):
        result = {(int(r['h']), int(r['a'])): r for r in rows}
        require(len(rows) == len(result), 'dispatch')
        return result

    def where(table, field):
        return {k for k, r in table.items() if float(r[field]) >= .5}

    angle = lookup(ledger('angles1', 'angles.csv'))
    trace = lookup(ledger('trace2', 'audit.csv'))
    require(set(trace) == where(angle, 'focus') and len(trace) == 143
            and len({h for h, _ in trace}) == 33
            and len({(h//3, a) for h, a in trace}) == 48
            and all(a >= 2 for _, a in trace), 'trace roster')
    require(all(r['penetrating'] == 'static' and not int(r['support_other'])
                and not int(r['all_tiles']) for r in trace.values()), 'trace coverage')
    require(sum(int(r['support_all']) > 0 for r in trace.values()) == 1, 'old proxy')
    for k in trace:
        require(len(angle[k]['frames'].split()) == 49, 'probe times')
    groups = lookup(ledger('join1', 'ledger.csv'))
    b = lookup(ledger('bind1'))
    t = lookup(ledger('transfer1'))
    s = lookup(ledger('support1'))
    for table in [groups, b, t, s, angle]:
        require(set(table) == {(h, a) for h in range(39) for a in range(34)}, 'full bank')
    y = where(groups, 'danger')
    legal = set(groups)-y
    g, u = where(b, 'g4'), where(b, 'free')
    require(where(b, 'guard') == g | u == where(b, 'shift_guard') == where(b, 'swap_guard'),
            'directional protection')
    owners = lookup(ledger('owner1'))
    require(set(owners) == g-u and len(y & set(owners)) == 7, 'withdrawals')
    require(sum(int(owners[k]['swept_other_unchanged']) > 0 for k in y & set(owners)) == 6
            and not any(int(owners[k]['swept_other']) for k in legal & set(owners)), 'sources')
    protected = where(t, 'measured_sphere')
    require(protected == where(t, 'measured_pair') == where(groups, 'final')
            and where(t, 'measured_paid_sphere') == where(t, 'measured_direct'), 'I8 control')
    extra = protected - where(t, 'measured')
    require(where(s, 'protect_sphere') == where(s, 'independent_sphere') == where(s, 'protect_pair')
            and extra == where(s, 'protect_sphere')-u, 'I7 control')
    require(len(extra) == 5 and extra <= y and len({h//3 for h, a in extra}) == 4 and
            all(a >= 2 for h, a in extra) and not protected & set(trace), 'protected cohort')
    require(len(y-protected) == 159 and len((y-protected) & where(groups, 'hit4')) == 6,
            'remaining opportunities')
    original_misses = {h for h, a in y-protected if a == 0}
    require(original_misses == {1, 4, 13}, 'original requests')
    require(all(float(groups[h, 0]['risk']) < float(groups[h, 0]['without']) < .5
                for h in original_misses), 'residual')
    for name in ('mixed1', 'decision1'):
        results = defaultdict(Counter)
        for r in ledger(name):
            v = results[r['method']]
            v[r['final']] += 1
            v['paid'] += int(r['paid'])
            require((r['final'] != 'REJECT' or r['truth'] == 'PENETRATION') and
                    (r['final'] != 'PASS' or r['truth'] != 'PENETRATION'), 'contradiction')
        doc = read('i68'+name)
        require(len(results) == 30, 'comparators')
        for method, counts in results.items():
            if name == 'mixed1':
                reject, free, remain, _ = doc['draws']['6804']['result'][method]
            else:
                s = doc['scores'][method]['10']
                reject, free, remain = s['new_reject'], s['free_pass'], s['pending']
            require([counts[k] for k in ('REJECT', 'PASS', 'UNKNOWN', 'paid')]
                    == [132+reject, free, remain, 90], method)
    print('E4.68-I private manifests, attribution, transfer and 34,020 decisions OK')


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
