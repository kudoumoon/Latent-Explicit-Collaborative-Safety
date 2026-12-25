"""Check the released count identities without loading private histories."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def near(a, b):
    assert math.isclose(a, b, abs_tol=1e-10, rel_tol=0.), (a, b)


def read():
    with (ROOT/'runs.csv').open() as f:
        record = list(csv.DictReader(f))[-1]
    data = (ROOT/'summary.json').read_bytes()
    assert record['exit'] == '0' and hashlib.sha256(data).hexdigest() == record['evidence_sha256']
    return json.loads(data)


def check(r):
    for setting, methods in r['results'].items():
        for key, t in methods.items():
            for field, count in [('block', 139), ('free', 617), ('contact', 3), ('silent', 92),
                                 ('all', 759), ('missing', 34), ('supported', 105)]:
                s = t[field]
                assert s['n'] == count and s['hit'] == s['first']+s['gain']-s['loss']
                assert s['hit'] <= s['any'] and s['first'] <= s['any']
                assert s['hit'] == s['tp']+s['fn'] == s['both']+s['only_hit']
                assert s['positive'] == s['tp']+s['fp']
                assert sum(s[k] for k in ('tp', 'fp', 'tn', 'fn', 'unknown')) == count
                assert sum(s[k] for k in ('both', 'only_alarm', 'only_hit', 'neither')) == count
            assert t['block']['only_hit'] == t['silent']['hit']
            assert t['missing']['hit'] == 0 and t['block']['hit'] == t['supported']['hit']
            c = t['costs']
            assert sum(c['sizes']) == 759 and c['selected'] == 759-t['all']['unknown']
            assert c['reads'] == sum(i*n for i, n in enumerate(c['sizes']))
            for ref, d in t['versus'].items():
                for u in (d, d['full']):
                    assert u['gain']-u['loss'] == u['hit']-u['ref']
                near(d['delta'], t['block']['macro']-methods[ref]['block']['macro'])
    for k, a in r['risks'].items():
        t = 'joint' if k == 'original' else k
        near(a['location']['total'], r['results']['one'][t]['block']['hit'])
        for metric in ('location', 'mirror', 'brier'):
            near(a[metric]['total']/a[metric]['n'], a[metric]['micro'])
    for x in r['matched']['command']+list(r['matched']['quartets'].values()):
        assert x['matched_n']+x['unmatched'] == x['support']['n']
        assert (x['control'] is None) == (x['matched_n'] == 0)
        for j, v in enumerate(x['delta']):
            near(v-x['all']['drop'][j], x['old_gap_both'][j])
            near(v, x['ablations']['original'][j])
    audit = json.loads((ROOT/'audit.json').read_bytes())
    groups, comparisons = audit['groups'], audit['paired']
    for key, item in r['results']['two'].items():
        level = item['block']
        assert level['hit'] == sum(t[key] for t in groups)
        near(level['macro'], sum(t[key]/t['n'] for t in groups)/len(groups))
    d = r['results']['two']['joint']['versus']['geom']
    assert sum(t['joint'] for t in comparisons) == d['gain']
    assert sum(t['geometry'] for t in comparisons) == d['loss']


def report(r):
    tab = r['results']
    print('|来源|首选|两处任有|精查命中|组均|换对 / 换错|漏警命中|原命令 /8|四处|近期|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k, item in tab['two'].items():
        b = item['block']
        four = tab['four'][k]['block']['hit'] if k in tab['four'] else '—'
        print(f"|{k}|{b['first']}|{b['any']}|{b['hit']}|{b['macro']:.2%}|"
              f"{b['gain']} / {b['loss']}|{item['silent']['hit']}|{item['command']['hit']}|"
              f"{four}|{tab['recent'][k]['block']['hit']}|")
    print()
    print('|来源|实际 0 / 1 / 2 处|逻辑摘要 / 去重|精查 / 去重|TP|FP|FN|TN|未选|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k, item in tab['two'].items():
        b = item['all']
        a = item['costs']
        sizes = ' / '.join(map(str, a['sizes']))
        print(f"|{k}|{sizes}|{a['reads']} / {a['unique']}|{a['selected']} / {a['unique_selected']}|"
              f"{b['tp']}|{b['fp']}|{b['fn']}|{b['tn']}|{b['unknown']}|")
    print()
    print('|方法 / 对照|新增 / 损失|组均差 pp|逐一删组 pp|均有两处的动作|该子集命中|')
    print('|---|---:|---:|---:|---:|---:|')
    for k in ['joint', 'C2_CG', 'mix', 'h_only', 'anchor', 'midpoint', 'shift_gap']:
        for ref, t in tab['two'][k]['versus'].items():
            if k == ref:
                continue
            lo, hi = t['leave']
            f = t['full']
            print(f"|{k} / {ref}|{t['gain']} / {t['loss']}|{t['delta']*100:+.2f}|"
                  f"[{lo*100:+.2f}, {hi*100:+.2f}]|{f['n']}|{f['hit']} / {f['ref']}|")


if __name__ == '__main__':
    data = read()
    check(data)
    report(data)
