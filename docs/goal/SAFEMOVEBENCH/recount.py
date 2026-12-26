"""Cross-check public aggregates against the five sealed development jobs.

Run from the research repository with PYTHONPATH=$PWD:$PWD/src. No inference,
holdout observation or raw image reads. See review.md for the arguments.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from experiments.E4_67_SafeMoveBench.verify import census, sample
from wms.safemove import require
from wms.smb import Development, ROUTES
from wms.smb_counterfactual import action_order
from wms.smb_evaluation import references


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_seal(path, row):
    for key, file in [('log', 'log'), ('packages', 'packages'), ('evidence', 'summary.json'),
                      ('manifest', 'manifest.sha256')]:
        require(sha(path/file) == row[key+'_sha256'], 'digest '+key)
    sealed = set()
    for line in (path/'manifest.sha256').read_text().splitlines():
        h, file = line.split('  ')
        require(Path(file).name == file and sha(path/file) == h, 'file digest')
        sealed.add(file)
    require(sealed == {f.name for f in path.iterdir()} - {'manifest.sha256'}, 'file set')
    for key, file in [('commit', 'commit'), ('exit', 'exit'), ('start_utc', 'start'),
                      ('end_utc', 'end')]:
        require((path/file).read_text().strip() == row[key], 'metadata '+key)
    for line in (path/'inputs.sha256').read_text().splitlines():
        h, file = line.split('  ')
        code = subprocess.check_output(['git', 'show', row['commit']+':'+file])
        require(hashlib.sha256(code).hexdigest() == h, 'code digest')
    return json.loads((path/'summary.json').read_text())


def overlap(d):
    scenes = {p: {r['scene'] for r in d.roster(p)} for p in ROUTES}
    parents = {p: {r['group'] for r in d.roster(p)} for p in ROUTES}
    refs = references(d, 'counterfactual')
    groups = defaultdict(list)
    for r in d.roster('counterfactual'):
        groups[r['group']].append((r['scene'], refs[r['trial']]))
    reverse = set()
    for uid, rows in groups.items():
        scene, blocked = next(x for x in rows if x[1][0]['status'] == 'BLOCK')
        for _, other in rows:
            if other[0]['status'] == 'FREE' and any(
                    n >= 29 and blocked[j]['status'] == 'FREE' and blocked[j]['static_safe']
                    and other[j]['status'] == 'BLOCK' and other[j]['static_safe']
                    for j, n in enumerate(action_order(uid))):
                reverse.add(scene)
    return dict(unique_groups=len(set.union(*parents.values())),
                unique_scenes=len(set.union(*scenes.values())),
                f1_and_main=len(parents['f1_control'] & parents['main']),
                cf_main_scenes=len(scenes['counterfactual'] & scenes['main']),
                diverse_f4=sum(r['family'] == 'F4' for r in d.roster('diverse')),
                reverse_scenes=len(reverse))


def main(doc, base, root):
    with (doc/'runs.csv').open() as f:
        runs = list(csv.DictReader(f))
    checks = json.loads((doc/'checks.json').read_text())
    require(len(runs) == 5 and {r['task'] for r in runs} == {'catalog', *ROUTES}, 'jobs')
    sources = {r['task']: base/r['run'] for r in runs}
    records = {}
    for r in runs:
        name = r['task']
        require(r['exit'] == '0' and verify_seal(sources[name], r) == checks[name], 'run')
        records[name] = set()
    for split in ('train', 'dev'):
        d = Development(root, split=split)
        print(split, json.dumps(overlap(d), sort_keys=True))
        for p in ROUTES:
            require(census(d, p) == checks['catalog'][split][p], 'catalog')
            rows = sample(d, p, p == 'counterfactual')
            refs = references(d, p)
            details = []
            for row in rows:
                file = sources[p]/(row['trial']+'.json')
                entry = json.loads(file.read_text())
                require(file not in records[p] and entry['trial'] == row['trial']
                        and entry['group'] == row['group'] and entry['family'] == row['family']
                        and entry['actions'] == len(refs[row['trial']]), 'case')
                records[p].add(file)
                details.append(entry)
            require(sum(x['rgb_only'] for x in details) == 1, 'RGB round trip count')
            report = dict(requests=len(details), groups=len({x['group'] for x in details}),
                          total=len(refs), steps=Counter(str(x['steps']) for x in details),
                          frames=Counter(str(x['shape'][0]) for x in details),
                          resolution=Counter(str(x['shape'][1:3]) for x in details))
            require(report == checks[p][split], 'decoded counts')
    for p, path in sources.items():
        require(set(path.glob('*.json')) == records[p] | {path/'summary.json'}, 'unlisted')
    print('Verified', sum(map(len, records.values())), 'development decodes')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
