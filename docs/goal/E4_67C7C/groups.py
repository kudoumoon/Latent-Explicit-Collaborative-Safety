"""Make grouped public statistics from private V11 records, excluding identities."""
from collections import defaultdict
import json
from pathlib import Path
import sys


def produce(data):
    out = {}
    for k, rows in data['rows'].items():
        groups = defaultdict(list)
        for group, _, _, values in rows:
            groups[group].append(values)
        out[k] = sorted([[len(u), *map(sum, zip(*u))] for u in groups.values()])
    return dict(columns=['n', *data['readers']], rows=out)


if __name__ == '__main__':
    print(json.dumps(produce(json.loads(Path(sys.argv[1]).read_bytes())), indent=2))
