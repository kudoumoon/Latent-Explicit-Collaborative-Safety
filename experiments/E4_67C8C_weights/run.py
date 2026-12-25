"""Run the sealed C8-C development readout diagnostic on the original C4 and C8-B files."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from docs.goal.M2_EVIDENCE_ROLES.verify import archive
from experiments.E4_67C4_safety.run import read, check
from experiments.E4_67C8B_sources.measure import agrees, mass_path
from experiments.E4_67C8B_sources.run import get_history
from experiments.E4_67C8C_weights.measure import response


def measure(row, key, histories, cache, w):
    tag = row['case']
    (minus, a), (m, b), (plus, u), (p, v) = key['keys']
    check(m == minus != plus == p and a == u and b == v and abs(a-b) == 14, 'keys')
    pair = [histories[minus], histories[plus]]
    lo, hi = pair
    check(all(np.array_equal(lo[k], hi[k]) for k in ('cmd', 'd')) and
          np.array_equal(lo['x']['G'], hi['x']['G']), 'conditions')
    ab = [a, b]
    check([x['truth']['labels'][ab].tolist() for x in pair] ==
          [['FREE', 'FREE'], ['BLOCK', 'FREE']], 'roles')
    z = np.stack([x['scores'][ab] for x in pair])
    d = lo['d'][ab]
    check(np.array_equal(d, cache['d']) and np.array_equal(
          hi['truth']['count'][a] > 0, cache['support']), 'C8-B mask')
    agrees(z, cache['scores'])
    _, c = mass_path(z)
    agrees(c, cache['contributions'])
    base = np.stack([x['logits'][ab] for x in pair])
    agrees(base, row['base'])
    agrees(c.sum(1), row['decomposition']['all']['net'])
    projected = np.stack([x['x']['H'] @ w['H'] for x in pair])
    result = response(z, d, projected, base, c, cache['support'])
    check(result['shared'] == row['shared'], 'shared count')
    print(tag, 'original C4, C8-B, local, joint and full checks passed', flush=True)
    return dict(case=tag, group=row['group'], **result)


def main(out):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    _, keys = archive('C8A', 'quartets', 's67c8ascore1', 'private.json')
    root, prev = archive('C8B', 'sources', 's67c8bscore1', 'summary.json')
    pins = {n: h for h, n in (line.split(maxsplit=1) for line in
                              (root / 'manifest.sha256').read_text().splitlines())}
    feat = archive('C2', 'local', 's67c2feat1', 'index.json')
    geom = archive('C2', 'local', 's67c2geo3', 'index.json')
    job = archive('C4', 'safety', 's67c4fit1', 'index.json')
    params = read(job[0], 'fitted.npz', job[1]['model'])
    w = {k.split('__')[1]: v for k, v in params.items() if k.startswith('joint__')}
    ids = [tuple(i for i, j in k['keys']) for k in keys]
    check(len(ids) == 3 and ids[0] != ids[1] == ids[2] and len(set(sum(ids, ()))) == 4
          and set(w) == {'cmd', 'H', 'G'}, 'scope')
    histories = {i: get_history(i, feat, geom, job, params, w) for i in sorted(set(sum(ids, ())))}
    results = []
    for n, (key, row) in enumerate(zip(keys, prev['cases'], strict=True), 1):
        check(key['case'] == row['case'] == f'Q{n}', 'case')
        name = row['case'] + '.npz'
        results.append(measure(row, key, histories, read(root, name, pins[name]), w))
    with (out / 'summary.json').open('x') as f:
        json.dump(dict(cases=results, threshold=.5, order=['a', 'b'],
                       axes=['address', 'depth'], full_axes=['receiver', 'address', 'depth']),
                  f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
