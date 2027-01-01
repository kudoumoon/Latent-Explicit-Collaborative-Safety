"""Check all motion assumptions, paired transitions and delayed-motion counterexamples."""
import csv
import hashlib
import sys
import json
from pathlib import Path


def require(ok, name):
    if not ok:
        raise ValueError(name)


def check():
    root = Path(__file__).parent/'results'
    jobs = json.loads((root/'c678_jobs.json').read_bytes())
    require(len(jobs) == 5 and all(job['exit'] == 0 for job in jobs), 'jobs')
    hashes = {job['job']: job['sha256'] for job in jobs}

    def read(stem, kind='summary'):
        data = (root/(stem+'.json' if kind == 'summary' else kind+'.json')).read_bytes()
        require(hashlib.sha256(data).hexdigest() == hashes['e469'+stem+'1'][kind+'.json'], stem)
        return json.loads(data)

    a, b, c = [read(s) for s in ('track', 'focus', 'arc')]
    examples = read('focus', 'examples')
    require(len(examples) == len({r['row'] for r in examples}) == 59, 'pairs')
    require(all(r['endpoint'] < -.001 and r['stop_bound'] >= -.001 for r in examples), 'shift')
    for scene, truth in [('inward', (322, 325, 1)), ('fixed', (223, 366, 59)),
                         ('outward', (134, 514, 0))]:
        def verify(t, safe=True):
            for label, n in zip(['PENETRATION', 'FREE', 'CONTACT'], truth):
                counts = [t[label+'_'+k] for k in ('PASS', 'REJECT', 'UNKNOWN')]
                require(sum(counts) == n and min(counts) >= 0, label)
                if safe:
                    require(counts[0 if label == 'PENETRATION' else 1] == 0, 'decision')
            return sum(v for k, v in t.items() if k.endswith('_UNKNOWN'))

        for arm, rec in a[scene].items():
            verify(rec['counts'], arm != 'stale')
        for arm, old in b[scene]['pool'].items():
            new = b[scene]['rig'][arm]
            gap = verify(old['counts']) - verify(new['counts'])
            require(gap == new['gained']-new['lost'], 'pool migration')
            if arm == 'carry':
                require(old['counts'] == a[scene][arm]['counts'], 'C6 carry')
                continue
            last = c[scene][arm]
            require(last['prior'] == new['counts'], 'C7 decision')
            delta = verify(last['prior']) - verify(last['counts'])
            require(delta == last['changes'] == sum(last['by_layout']), 'arc gains')
            require(last['certificates'] <= last['counts']['CONTACT_PASS'], 'contact')
            print(scene, arm, 'unknown', verify(last['counts']), 'new', delta,
                  'contact proofs', last['certificates'])


    require(hashes['e469focus1']['payload.sha256'] ==
            'c5f63616b1ed2c2c6468f42634974169dc47c137266eff92f2772459865638ce', 'C8 parent')
    for arm in ('speed', 'bounded', 'gentle', 'linear'):
        passes = c['fixed'][arm]['counts']['CONTACT_PASS']
        require(passes == (len(examples) if arm == 'linear' else 0), 'delayed motion')
    if len(sys.argv) == 2:
        audit_private(Path(sys.argv[1]), hashes, examples)


def audit_private(archive, hashes, examples):
    def load(job):
        path = archive/job/'cases.csv'
        require(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[job]['cases.csv'], job)
        with path.open() as stream:
            return list(csv.DictReader(stream))

    def key(r):
        return tuple(r[k] for k in ('scene', 'arm', 'history', 'side', 'prefix'))

    orig = [r for r in load('e469focus1') if r['policy'] == 'rig' and r['arm'] != 'carry']
    final = load('e469arc1')
    before = {key(r): r for r in orig}
    require(len(before) == len(orig) == len(final) == len(set(map(key, final))) == 2268, 'roster')
    for row in final:
        old = before[key(row)]
        require(row['prior'] == old['state'] and row['truth'] == old['truth']
                and float(old['stop_gap']) >= -.001 and old['cost'] == '64', 'brake receipt')
    for arm in ('speed', 'bounded', 'gentle', 'linear'):
        panel = [r for r in final if r['scene'] == 'fixed' and r['arm'] == arm]
        require(len(panel) == 189, 'review set')
        for e in examples:
            row = panel[e['row']]
            old = before[key(row)]
            shift = .01*(1-e['t'])**2
            require(row['truth'] == 'CONTACT' and float(old['q']) == e['t']+.125
                    and abs(float(old['stop_gap'])-shift-e['stop_bound']) < 1e-10
                    and row['state'] == ('PASS' if arm == 'linear' else 'UNKNOWN'), 'delayed pair')
    print('Verified C7 to C8 braking and paired motion conflicts')


if __name__ == '__main__':
    check()
