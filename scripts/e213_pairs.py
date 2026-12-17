"""Read-only checks and new derived tables for D02. No simulator calls."""
from collections import defaultdict, Counter
import csv
from pathlib import Path
import sys


def read(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def dump(path, rows):
    with path.open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(root):
    groups = defaultdict(dict)
    by_motion = defaultdict(Counter)
    for r in read(root / 'results.csv'):
        key = tuple(r[k] for k in ('budget', 'panel', 'seed', 'world', 'cid'))
        assert r['arm'] not in groups[key]
        groups[key][r['arm']] = r
        cid = r['cid']
        motion = 'lateral' if cid in ('left', 'right') else 'line' if cid.startswith('line') else cid
        count = by_motion[r['budget'], r['panel'], r['arm'], motion]
        count[r['truth'] + '_' + r['decision']] += 1
    assert len(groups) == 672
    flips = []
    for key, by_arm in sorted(groups.items()):
        a, b, c, d = (by_arm[k] for k in ('A00', 'A10', 'A01', 'A11'))
        assert len(by_arm) == 11 and len({r['ref'] for r in by_arm.values()}) == 1
        for u, v in [(a, c), (b, d)]:
            for k in ('source_tick', 'source_pixel', 'physical', 'gap', 'old_hits'):
                assert u[k] == v[k]
        assert a['missing'] == b['missing'] and c['missing'] == d['missing']
        if a['truth'] == 'PENETRATION':
            row = dict(zip(('budget', 'panel', 'seed', 'world', 'cid'), key))
            row.update({k: by_arm[k]['decision'] for k in ('A00', 'A10', 'A01', 'A11')})
            row.update(missing_before=a['missing'], missing_after=c['missing'],
                       hits_before=a['old_hits'], hits_after=d['old_hits'],
                       gap_before=a['gap'], gap_after=d['gap'],
                       risk_flip=int(a['decision'] == 'UNKNOWN' and c['decision'] == 'PASS'
                                     and d['decision'] == 'REJECT'))
            flips.append(row)
    assert len(flips) == 96
    motions = []
    for key, count in sorted(by_motion.items()):
        row = dict(zip(('budget', 'panel', 'arm', 'motion'), key))
        row.update({a + '_' + b: count[a + '_' + b]
                    for a in ('FREE', 'CONTACT', 'PENETRATION') for b in ('PASS', 'REJECT', 'UNKNOWN')})
        motions.append(row)
    dump(root / 'motions.csv', motions)
    dump(root / 'flips.csv', flips)
    print('matched keys', len(groups), 'risks', len(flips), 'flips', sum(r['risk_flip'] for r in flips))


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
