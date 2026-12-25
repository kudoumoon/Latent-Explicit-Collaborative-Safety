"""Reproduce the public C8-A table from the 60 de-identified raw logits."""
import csv
import hashlib
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
blob = (root / 'summary.json').read_bytes()
with (root / 'runs.csv').open() as f:
    run, = csv.DictReader(f)
if hashlib.sha256(blob).hexdigest() != run['evidence_sha256'] or run['exit'] != '0':
    raise ValueError('receipt')
data = json.loads(blob)
if (data['order'] != ['minus_a', 'minus_b', 'plus_a', 'plus_b'] or
        data['truth'] != ['FREE', 'FREE', 'BLOCK', 'FREE'] or data['threshold'] != 0.5):
    raise ValueError('axes')
cases = data['cases']
if len(cases) != 3 or len({c['group'] for c in cases}) != 2 or data['screened'] != 56:
    raise ValueError('scope')

print('|四格|方法|−a|−b|+a|+b|Δa|Δb|D|报警顺序|')
print('|---|---|---:|---:|---:|---:|---:|---:|---:|---|')
for c in cases:
    if set(c['methods']) != {'joint', 'joint_mean', 'geometry', 'command', 'NPW'}:
        raise ValueError('methods')
    for method, row in c['methods'].items():
        x = row['logit']
        p = [1 / (1 + math.exp(-z)) for z in x]
        y = [int(z >= .5) for z in p]
        da, db = x[2]-x[0], x[3]-x[1]
        d = (x[2]-x[3]) - (x[0]-x[1])
        v = p + [da, db, d, abs(da), abs(db), x[2]-x[3], x[0]-x[1]]
        w = row['probability'] + [row[k] for k in
                                ('da', 'db', 'D', 'abs_da', 'abs_db', 'plus_gap', 'minus_gap')]
        if not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-14)
                   for a, b in zip(v, w, strict=True)):
            raise ValueError('public arithmetic')
        if (y != row['alarm'] or row['flip_a'] != y[2]-y[0] or row['flip_b'] != y[3]-y[1]
                or row['larger_a'] != (abs(da) > abs(db))):
            raise ValueError('alarm or magnitude')
        cells = [c['case'], method, *(f'{z:.4f}' for z in x + [da, db, d]), ''.join(map(str, y))]
        print('|' + '|'.join(cells) + '|')
