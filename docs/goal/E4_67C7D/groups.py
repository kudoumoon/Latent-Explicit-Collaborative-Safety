"""Public sums by group, with per-history weighting for the same-address measures."""
from collections import defaultdict
import json
from pathlib import Path
import sys


def release(data):
    result = {}
    for name, rows in data['rows'].items():
        batches = defaultdict(lambda: defaultdict(list))
        for g, i, j, values in rows:
            batches[g][i].append(values)
        grouped = []
        for members in batches.values():
            raw = [x for m in members.values() for x in m]
            means = [[sum(col)/len(m) for col in zip(*m)] for m in members.values()]
            grouped.append([len(raw), list(map(sum, zip(*raw))),
                            len(means), list(map(sum, zip(*means)))])
        result[name] = sorted(grouped)
    return dict(methods=data['methods'], rows=result)


if __name__ == '__main__':
    print(json.dumps(release(json.loads(Path(sys.argv[1]).read_bytes())), indent=2))
