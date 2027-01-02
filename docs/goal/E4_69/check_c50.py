"""Validate the public C50 table or a private deployment against its frozen digest."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

PIN = '18469f637bc970a82ac71566690e1f41d8b54b8457cf4f59e0c0dc2c75fe4805'


def check(ok, name):
    if not ok:
        raise ValueError(name)


def pinned(path, digest):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest, path.name)
    return data


def verify(d):
    expected = {'train_source':(56,14), 'development':(71,53), 'original_dev':(65,1),
                'p2_diagnostic':(324,5), 'external_diagnostic':(471,47),
                'legacy_mixed':(692,2), 'pending_review':(21,6),
                'test_id':(0,0), 'test_ood':(0,0)}
    check(d['version']=='LECS-v1.0' and not d['raw_train_dev_disjoint'], 'version')
    check(d['roles'].keys()==d['files'].keys()==expected.keys(), 'roles')
    source, direction = Counter(), Counter()
    for role, r in d['roles'].items():
        check((r['groups'], r['blocks']) == expected[role], role)
        for field in ('directions','uses','tasks','original'):
            check(sum(r[field].values())==r['groups'], field)
        source.update(r['original'])
        direction.update(r['directions'])
    for field, counts in [('source',source), ('directions',direction)]:
        check(counts==d['baseline'][field] and sum(counts.values())==1700, field)
    check(sum(r['blocks'] for r in d['roles'].values()) == d['checked_blocks'] == 128, 'blocks')
    check(d['roles']['train_source']['uses'] ==
          dict(paired_regression=22, reference_only=20, simulation_only=4, single_step_audit=10),
          'scope')


def verify_private(root, d, dataset):
    raw = pinned(dataset/'samples.csv', d['inputs']['samples.csv'])
    catalogue = {r['id']:r for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))}
    for name in ('bench.py','audit/split_manifest.csv'):
        pinned(dataset/name,d['inputs'][name])
    status = {}
    rows = set()
    owners = {}
    check(set(p.stem for p in (root/'allocation').glob('*.csv')) == set(d['roles']), 'file list')
    for role, sha in d['files'].items():
        raw = pinned(root/'allocation'/(role+'.csv'), sha)
        subset = list(csv.DictReader(io.StringIO(raw.decode('utf-8'), newline='')))
        check(len(subset) == d['roles'][role]['groups'], role)
        status[role] = Counter()
        for r in subset:
            original = catalogue[r['id']]
            check(original['limit']==r['scope'] and all(original[k]==r[k] for k in
                  ('source','direction','protocol','subset')), 'changed use')
            status[role][original['status']] += 1
            check(r['id'] not in rows and r['role']==role and r['test_release']=='未签发', role)
            rows.add(r['id'])
            check(owners.setdefault(r['block_id'], role)==role, 'shared block')
        check(Counter(r['usage'] for r in subset)==d['roles'][role]['uses'], role)
    check(rows==catalogue.keys(), 'catalogue coverage')
    print(json.dumps(status, ensure_ascii=False, sort_keys=True, indent=2))
    check(len(rows)==1700 and len(owners)==128, 'private coverage')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        root = Path(__file__).resolve().parent/'results'/'c50'
        d = json.loads(pinned(root/'c50_allocation.json', PIN))
        jobs = json.loads((root/'jobs.json').read_bytes())
        check({r['job']:r['exit'] for r in jobs} == {'e469partition1':0,'e469test24':0}, 'jobs')
        check(next(r for r in jobs if r['job']=='e469partition1')['sha256']['allocation.json']
              == PIN, 'archive')
    elif len(sys.argv) == 3:
        root = Path(sys.argv[1])
        d = json.loads(pinned(root/'allocation.json', PIN))
        verify_private(root, d, Path(sys.argv[2]))
    else:
        raise SystemExit('Usage: check_c50.py [private_dir dataset_root]')
    verify(d)
    print('C50 OK: 1700 groups, 128 blocks. No formal test released.')
