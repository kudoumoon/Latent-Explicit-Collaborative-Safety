"""Postprocess C49 in the trusted workspace; never open sample files."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

FIELDS = '历史观测 多历史关联 候选动作 几何真值 历史物证 碰撞责任 缺证状态 动作对照 未来复查 输入隔离 独立性'.split()


def read_csv(f, sha):
    data = f.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError('modified '+f.name)
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def run(archive, root, dest):
    job = next(x for x in json.loads((archive/'jobs.json').read_text()) if x['job']=='e469lineage1')
    run_dir = archive/job['job']
    pins = job['sha256']
    summary = (run_dir/'lineage.json').read_bytes()
    if hashlib.sha256(summary).hexdigest() != pins['lineage.json']:
        raise ValueError('summary')
    metadata = json.loads(summary)['digests']
    rows = read_csv(run_dir/'restricted.csv', pins['restricted.csv'])
    cov = {r['id']:r for r in read_csv(root/'handoff/coverage.csv', metadata['coverage'])}
    samples = {r['id']:r for r in read_csv(root/'samples.csv', metadata['samples'])}
    full = Counter()
    patterns = Counter()
    remaining = []
    for row in rows:
        uid = row['id']
        sample = samples[uid]
        pending = [f for f in FIELDS if not cov[uid][f].startswith('实证')]
        if len(FIELDS)-len(pending) != int(row['coverage']):
            raise ValueError('inconsistent dimensions')
        if not pending:
            links = [x for x in row['links'].split('|') if x and x!='scene_only']
            full['+'.join(links) or 'none'] += 1
        if row['block_links'] or sample['direction']!='P1' or sample['subset']!='main':
            continue
        remaining.append(dict(id=uid, block=row['block'], protocol=row['protocol'],
                              source=sample['source'], gaps='|'.join(pending),
                              scope=row['scope'], release=row['release']))
        patterns[(sample['source'],row['protocol'],'|'.join(pending))] += 1
    focus = {r['block'] for r in remaining if r['gaps']=='独立性'}
    block_rows = [r for r in rows if r['block'] in focus]
    if {r['id'] for r in block_rows} != {r['id'] for r in remaining if r['block'] in focus}:
        raise ValueError('also include related records outside main')
    with (dest/'review_only.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(remaining[0]))
        writer.writeheader()
        writer.writerows(sorted((x for x in remaining if x['block'] in focus),
                                key=lambda x:(x['block'],x['id'])))
    with (dest/'scope.json').open('x') as f:
        json.dump(dict(full=full, remaining=len(remaining), blocks=len(focus), linked=len(block_rows),
                       patterns=[[*k,v] for k,v in sorted(patterns.items())]),
                  f, indent=2, ensure_ascii=False, sort_keys=True)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
