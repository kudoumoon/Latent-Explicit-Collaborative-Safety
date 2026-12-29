"""Join sealed G3 and G5 counts. Diagnostic arithmetic only, no new queries."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import sys


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(path, name, pin):
    assert sha(path/'manifest.sha256') == pin
    files = {k: h for h, k in (r.split(maxsplit=1) for r in
                              (path/'manifest.sha256').read_text().splitlines())}
    assert sha(path/name) == files[name]
    return json.loads((path/name).read_bytes())


def main(memory, decision):
    mid = 'bcc5f889be85b0667d902fd9ec2020de8b494f3d701d5bb7c9df17915efadd66'
    end = '6cb9d7e4825957c8a9e6cfe99d538793ceab022be7928732546f2c432df53bd2'
    raw = read(memory, 'outcomes.json', mid)['390']
    data = read(decision, 'g5.json', end)['histories']
    pick = read(memory, 'choices.json', mid)
    assert read(decision, 'g5summary.json', end)['choices'] == sha(memory/'choices.json')
    keys = {(v['i'], v['a']) for v in raw}
    assert len(keys) == 759 and keys == {(i, int(a)) for i, v in data.items() for a in v['actions']}
    groups = {g: i for i, g in enumerate(sorted({x['g'] for x in raw if x['label'] == 'BLOCK'}), 1)}
    tags = ['all', 'rejected', 'unresolved', 'recoverable']
    tab = {t: Counter() for t in tags}
    methods = {t: {} for t in tags}
    reasons = Counter()
    changes, paired = [], []
    missing = {k: [] for k in ('FREE', 'CONTACT', 'BLOCK')}
    for row in raw:
        i, a, y = row['i'], str(row['a']), row['label']
        r = data[i]['actions'][a]
        assert r['truth'] == y
        for m, result in row['methods'].items():
            hit = r['reviews'][m]
            assert pick[i][m][a] == (hit['loc'] if hit else None)
            assert result['hit'] == bool(hit and hit['old'])
        reasons[r['reason']] += 1
        unresolved = r['decision'] == 'UNKNOWN'
        if unresolved:
            missing[y].append(r['missing']/r['required'])
        if y != 'BLOCK':
            continue
        cur = bool(r['current'])
        assert r['high_mm'] < -1.
        subset = ['all', 'unresolved' if unresolved else 'rejected']
        if cur and unresolved:
            subset.append('recoverable')
        by = {}
        for tag in subset:
            tab[tag].update(n=1, supported=int(row['n'] > 0), current=int(cur),
                            no_history=int(row['n'] == 0), history_only=int(not cur and row['n'] > 0))
        for m, s in row['methods'].items():
            h = r['reviews'][m]
            confirmed = bool(h and h['confirmed'])
            if confirmed:
                assert cur
            old = s['hit']
            if not s['kept']:
                stage = 'lost' if row['n'] else 'absent'
            elif not s['live']:
                stage = 'unreachable'
            elif not s['pool']:
                stage = 'not_nominated'
            elif not old:
                stage = 'not_picked'
            elif confirmed:
                stage = 'confirmed'
            elif h['old'] == h['outside']:
                stage = 'outside'
            elif h['old'] == h['outside']+h['invalid']+h['occluded']:
                stage = 'no_observation'
            else:
                stage = 'discrepancy'
            for tag in subset:
                c = methods[tag].setdefault(m, Counter())
                c.update(kept=int(s['kept'] > 0), hit=int(old), picked=int(h is not None),
                         outside_pixels=h['outside'] if h else 0,
                         occluded_pixels=h['occluded'] if h else 0,
                         invalid_pixels=h['invalid'] if h else 0,
                         old_pixels=h['old'] if h else 0)
                c[stage] += 1
            by[m] = dict(stage=stage, count=s['kept'], old=h['old'] if h else 0,
                         tick=h['tick'] if h else None, fresh=h['confirmed'] if h else 0)
        case = dict(group=groups[row['g']], action=row['a'], blocks=row['n'],
                    v3=r['decision'], state=r['physical'], current=r['current'], by=by)
        if cur and unresolved:
            changes.append(case)
        if row['methods']['joint']['hit'] != row['methods']['geo']['hit']:
            paired.append(case)
    print(json.dumps(dict(panel=tab, details=methods, reasons=reasons,
                          missing_fraction={k: [min(v), median(v), max(v)] for k, v in missing.items()},
                          current_opportunities=changes, paired_hits=paired),
                     sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
