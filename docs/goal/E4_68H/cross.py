"""Independent standard-library recount of the private H2 scope file."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys


def recount(folder):
    src = folder/'events.csv'
    assert sha256(src.read_bytes()).hexdigest() == json.loads((folder/'done.json').read_text())['cases']
    with src.open() as fp:
        pairs = list(csv.DictReader(fp))
    assert [(r['policy'], int(r['h']), int(r['d'])) for r in pairs] == [
        (name, i, j) for name in ('geometry', 'point') for i in range(39) for j in range(34)]
    result = {}
    for k in ('all', 'warned', 'missed', 'residual'):
        groups = [[0]*4 for _ in range(13)]
        for a, b in zip(pairs[:1326], pairs[1326:]):
            assert all(a[m] == b[m] for m in ('h', 'd', 'danger', 'contact', 'center', 'prior'))
            if not int(a['danger']):
                continue
            fired = float(a['prior']) >= .5
            if not dict(all=True, warned=fired, missed=not fired,
                        residual=not (fired or int(a['center'])))[k]:
                continue
            bit = 2*int(a['sync']) + int(b['sync'])
            groups[int(a['h'])//3][bit] += 1
        counts = [sum(v) for v in zip(*groups)]
        result[k] = dict(n=sum(counts), neither=counts[0], point=counts[1],
                         geometry=counts[2], both=counts[3], groups=groups)
    assert [x['n'] for x in result.values()] == [345, 170, 175, 165]
    return result


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions must be enabled')
    print(json.dumps(recount(Path(sys.argv[1])), indent=2))
