"""Verify public aggregates, the per-group table, code digests and links."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def check(ok, item):
    if not ok:
        raise ValueError(item)


def read(name):
    return json.loads((HERE / name).read_bytes())


def totals(rows):
    keys = {k for row in rows for k in row}
    return {k: sum(row.get(k, 0) for row in rows) for k in keys}


def run():
    receipts = read('receipts.json')
    anchor = read('../E4_68E/intake.json')['stamp']
    check((HERE / 'sources.sha256').read_text().split()[0] == anchor, 'source')
    check(len(receipts) == 4, 'runs')
    for name, r in receipts.items():
        check(r['exit'] == '0' and r['start'] < r['end'] and
              r['commit'] == '671518a7fe73f2582dd616a94f7071cb4aa997bc', 'run')
        check(read(name + '.json')['pin'] == anchor, name)
        for path, digest in r['files'].items():
            if path == 'results.json' or path.endswith('.py'):
                p = HERE / (name + '.json' if path == 'results.json' else path)
                check(hashlib.sha256(p.read_bytes()).hexdigest() == digest, p)
    a, b, c, d = [read(n + '.json') for n in ('profile', 'points', 'sets', 'opportunities')]
    for data, key in [(b, 'groups'), (c, 'by_group'), (d, 'groups')]:
        vals = totals(data[key].values())
        check(len(data[key]) == 13, key)
        check(all(math.isclose(v, data['total'].get(k, 0)) for k, v in vals.items()), key)
    counts = Counter()
    markdown = (HERE / 'audit.md').read_text()
    for row in a['groups']:
        i, y = row['group'], row['labels']
        counts.update(y)
        x, z, v = row['points'], row['structure'], c['by_group'][i]
        w = d['groups'][i]
        check(sum(y.values()) == 102 and v['triads'] == z['trio_flip'] == v['best_2'], i)
        check(x.get('all_both_miss_any_timed_hit', 0) == b['groups'][i]['miss_both'], i)
        check(v.get('disjoint', 0) == w.get('disjoint', 0) and w.get('equal_length', 0) == 0, i)
        fcb = '/'.join(str(y.get(k, 0)) for k in ['FREE', 'CONTACT', 'BLOCK'])
        entries = [fcb, f"{x['all_both_miss_any_timed_hit']}/{x['active_blocks']}",
                   format(v['sites'], ','), f"{v['best_1']}/{v['triads']}",
                   f"{w['disjoint']}/{w['pairs']}" if w.get('pairs') else '无可比对']
        line, = [s for s in markdown.splitlines() if s.startswith('|' + i + '|')]
        check(line.split('|')[3:-1] == entries, i)
    check(counts == dict(FREE=977, CONTACT=4, BLOCK=345), 'labels')
    for k in ['by_trend', 'by_joint', 'by_length']:
        t = totals(a[k].values())
        check(all(t[v] == counts[v] for v in counts), k)
    check(a['counts']['additive_errors'] == 2 and a['counts']['crossings'] == 32, 'order')
    check(b['total']['any_1mm'] == 90 and c['total']['best_1'] == 35, 'cover')
    check(d['total']['some_history_disjoint_joint_danger'] == 29, 'pairs')
    for p in HERE.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)', p.read_text()):
            check((p.parent / link.split('#')[0]).exists(), link)
    print('PASS | 4 receipts, 13 groups, 1326 actions, 45 changed triads, 88 pairs, links')


if __name__ == '__main__':
    run()
