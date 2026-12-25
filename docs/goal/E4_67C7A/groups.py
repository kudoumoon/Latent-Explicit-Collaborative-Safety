"""Export paired group sufficient statistics without source identifiers."""
import json
from collections import defaultdict
from pathlib import Path
import sys

keep = ['rank', 'top', 'exclusive', 'brier', 'margin', 'original_brier', 'supported']
raw = json.loads(Path(sys.argv[1]).read_text())
result = {}
for metric in keep:
    by_group = defaultdict(list)
    for group, unit, index, values in raw['rows'][metric]:
        by_group[group].append(values)
    cells = [dict(n=len(rows), sums=list(map(sum, zip(*rows, strict=True))))
             for rows in by_group.values()]
    result[metric] = sorted(cells, key=lambda d: (d['n'], d['sums']))
print(json.dumps(dict(names=raw['names'], groups=result), allow_nan=False))
