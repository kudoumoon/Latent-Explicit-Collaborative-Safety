"""Reconstruct paired counts from sealed f68look1, without publishing addresses."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys


def pairing(path):
    methods = {'risk_site': {}, 'geometry': {}}
    with path.open() as f:
        for row in csv.DictReader(f):
            if row['method'] not in methods:
                continue
            table = methods[row['method']]
            key = int(row['h']), int(row['d'])
            assert key not in table
            table[key] = row
    universe = {(h, d) for h in range(39) for d in range(34)}
    first, second = methods.values()
    assert first.keys() == second.keys() == universe
    results = {}
    for tag in ['sync', 'source', 'static']:
        pairs = dict(both=0, risk_site_only=0, geometry_only=0, neither=0)
        for key in universe:
            a, b = first[key], second[key]
            assert a['label'] == b['label']
            available = tag + '_eligible'
            assert a[available] == b[available]
            col = tag + '_shared'
            x, y = int(a[col]), int(b[col])
            assert x in (0, 1) and y in (0, 1)
            if a['label'] != 'BLOCK' or not int(a[available]):
                assert not (x or y)
                continue
            name = (('neither', 'geometry_only'), ('risk_site_only', 'both'))[x][y]
            pairs[name] += 1
        results[tag] = pairs
    return dict(results=results, input_sha256=sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    print(json.dumps(pairing(Path(sys.argv[1])), indent=2, sort_keys=True))
