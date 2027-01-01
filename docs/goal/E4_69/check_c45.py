"""Verify C4/C5 summaries and compute newly covered original requests."""
import hashlib
import json
from pathlib import Path


def require(ok, label):
    if not ok:
        raise ValueError(label)


def main():
    root = Path(__file__).parent/'results'
    jobs = json.loads((root/'c45_jobs.json').read_bytes())
    require(len(jobs) == 5 and all(j['exit'] == 0 for j in jobs), 'jobs')
    pins = {k: v for j in jobs for k, v in j['sha256'].items()}

    def checked(name):
        body = (root/name).read_bytes()
        require(hashlib.sha256(body).hexdigest() == pins[name], name)
        return json.loads(body)

    s = checked('system.json')['system']
    for part, size in [('original', 195), ('stop', 195), ('extras', 6240)]:
        a = s[part]
        require(a['all']['n'] == size == a['common']['n']+a['missing']['n'], part)
        for mode in ('v3', 'last'):
            states = a['all'][mode].values()
            require(sum(sum(t.values()) for t in states) == size and
                    all(t.keys() <= {'REJECT', 'UNKNOWN'} for t in states), mode)
    base = s['original']['common']
    require(sum(t['UNKNOWN'] for t in base['v3'].values()) == base['n'] == 162, 'common')
    require(all(arm['post'] == base['v3'] for arm in base['arms'].values()), 'transitions')
    d = checked('paid.json')
    require(d['n'] == 39 and d['block'] == 13 and len(set(d['components'])) == 11, 'F3')
    for mode, cost in [('all', 429), ('novel', 417)]:
        require(len(d[mode]) == 7, 'arms')
        for name, row in d[mode].items():
            for fee in ('1', '4'):
                r = row[fee]
                require(r['valid'] == r['cost'] == cost*39*int(fee), 'read count')
                require(not r['inside'] and (mode == 'all' or r['known'] == 0), 'static, overlap')
                stats = []
                for k in ('source', 'sync'):
                    hits = set(r[k])
                    require(set(r[k+'_own']) <= hits <= set(d['available'][mode][k]), 'support')
                    require(set(row['1'][k]) <= hits, 'prefix')
                    require(r[k] == d['all'][name][fee][k], 'concordance')
                    stats.append((len(hits), len(hits-set(d['available']['known'][k]))))
                if mode == 'novel':
                    print(name, fee, *stats)


if __name__ == '__main__':
    main()
