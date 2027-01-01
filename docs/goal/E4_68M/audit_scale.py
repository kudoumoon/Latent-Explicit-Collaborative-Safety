"""Rebuild original requests and alarm transitions from sealed private M73 files."""
from pathlib import Path
from hashlib import sha256
import json
import sys

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(job, sha):
    blob = (job/'done.json').read_bytes()
    check(sha256(blob).hexdigest() == sha, 'done')
    p = json.loads(blob)
    path = job/'physical.npz'
    check(sha256(path.read_bytes()).hexdigest() == p['files'][path.name], 'cases')
    keys = ('ids', 'active_block', 'fixed_block', 'contact', 'y', 'fold', 'component',
            'allowed', 'baseline', 'reference', 'linked')
    with np.load(path, allow_pickle=False) as data:
        z = {k: data[k] for k in (*keys, *p['paths'], 'roll')}
        for j in range(4):
            train = data[f'train_{j}']
            test = z['fold'] == j
            check(np.array_equal(train, z['allowed'] & ~test), 'mask')
            check(not np.intersect1d(z['component'][train], z['component'][test]).size, 'fold')
    return p, z


def counts(z, yes, keep):
    a, f, t = (z[k] for k in ('active_block', 'fixed_block', 'contact'))
    return [int((yes & keep & x).sum()) for x in (a & ~f, a & f, ~a & f, ~(a | f | t), t)]


def main(*pairs):
    models, result = [], {}
    original = np.arange(34)[None, :] == 0
    for i in range(0, len(pairs), 2):
        p, z = load(Path(pairs[i]), pairs[i+1])
        key = p['stage']
        models.append(z)
        arm = {}
        for name in (*p['paths'], 'roll'):
            yes = z[name] >= 0.
            item = p['curves']['whole']['methods'][name]
            check(counts(z, yes, True) == item['alarm'] and
                  counts(z, yes & ~z['baseline'], True) == item['add'], name)
            arm[name] = dict(original=counts(z, yes, original),
                             extended=counts(z, yes, ~original),
                             new_original=counts(z, yes & ~z['baseline'], original))
        result[key] = arm
    check(list(result) == ['core', 'linked', 'all'], 'order')
    check(all(np.array_equal(z[k], old[k]) for old in models for k in
              ('ids', 'y', 'component', 'active_block', 'fixed_block', 'contact', 'fold')), 'order')
    result['original'] = dict(total=counts(z, True, original), base=counts(z, z['baseline'], original),
                              reference=counts(z, z['reference'], original))
    for label, a, b in [('scale', models[0]['full'], z['full']),
                        ('teaching', z['plain'], z['full']), ('geometry', z['geometry'], z['full'])]:
        changes = {}
        for direction, mask in [('on', (a < 0.) & (b >= 0.)), ('off', (a >= 0.) & (b < 0.))]:
            changes[direction] = dict(total=counts(z, mask, True), original=counts(z, mask, original),
                                      rows=[[int(z['ids'][r]), int(j), float(a[r, j]), float(b[r, j])]
                                            for r, j in zip(*np.where(mask & z['active_block']))])
        result[label] = changes
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
