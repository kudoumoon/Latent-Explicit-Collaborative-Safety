"""Public aggregate consistency, optionally followed by server-only row arithmetic."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def check(ok):
    if not ok:
        raise ValueError('inconsistent C3 results')


def main(folder=None):
    root = Path(__file__).parent
    raw = (root/'summary.json').read_bytes()
    d = json.loads(raw)
    with (root/'runs.csv').open() as f:
        check([r['evidence_sha256'] for r in csv.DictReader(f) if r['evidence'] == 'summary.json']
              == [hashlib.sha256(raw).hexdigest()])
    v, a = d['views'], d['actions']
    cnt = d['view_counts']
    check(cnt['zero']+cnt['single']+cnt['multi'] == cnt['all'] == v['all']['n'])
    check(v['reachable']['n']+cnt['multi_missing'] == v['multi']['n'] == cnt['multi'])
    check(a['BLOCK']['n'] == 139 and a['supported']['n'] == 105 and a['mirror_rank']['n'] == 55)
    for m, r in v['multi']['methods'].items():
        p = d['rotation_diff'][m]
        check(r['total']-v['multi']['methods']['rotation']['total'] == p['repaired']-p['broken'])
    for m, r in a['BLOCK']['methods'].items():
        p = d['cg_diff'][m]
        check(r['total']-87 == p['gain']-p['loss'])
    for name, table in [('association', v['multi']), ('retrieval', a['BLOCK'])]:
        print(name, table['n'], table['groups'])
        for m, r in table['methods'].items():
            print(m, r['total'], round(r['macro'], 6))
    if folder is None:
        return
    b = Path(folder)
    check((b/'summary.json').read_bytes() == raw)
    for panel, (tables, by_history) in zip(json.loads((b/'group_rows.json').read_bytes()),
                                           [(v, True), (a, False)], strict=True):
        for key, rows in panel.items():
            t = tables[key]
            check(sum(x['n'] for x in rows) == t['n'])
            for method, r in t['methods'].items():
                groups = defaultdict(list)
                for x in rows:
                    if x['n']:
                        groups[x['group']].append((x['value'][method], x['n']))
                check(len(groups) == t['groups'])
                val = []
                for g in groups.values():
                    val.append(sum(s/n for s, n in g)/len(g) if by_history else
                               sum(s for s, n in g)/sum(n for s, n in g))
                check(math.isclose(sum(val)/len(val), r['macro'], abs_tol=1e-12))
    records = list(map(json.loads, (b/'private.jsonl').read_text().splitlines()))
    index = {(r['i'], r['a']): r for r in records}
    check(len(index) == len(records) == 782)
    check(Counter(x['label'] for x in records) == d['action_counts'])
    for m in a['BLOCK']['methods']:
        blocked = [x for x in records if x['label'] == 'BLOCK']
        check(sum(x['hits'][m] > 0 for x in blocked) == a['BLOCK']['methods'][m]['total'])
        pairs = [(x, index[x['i'], x['a']+(14 if x['a'] < 20 else -14)])
                 for x in blocked if x['a'] >= 6]
        scores = [(x['score'][m], y['score'][m]) for x, y in pairs if y['label'] == 'FREE']
        check(len(scores) == 55)
        check(sum((x > y)+.5*(x == y) for x, y in scores) == a['mirror_rank']['methods'][m]['total'])


if __name__ == '__main__':
    main(*sys.argv[1:])
