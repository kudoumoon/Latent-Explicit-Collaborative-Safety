"""Reconstruct only registered summaries and paired diagnostics. Never nominate again."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C8F_sources.run import (archive, check, sha, read, inputs, evaluate, dump)

PARENT = 'cf821a0c48e1511b2c66b1919200d30ff6ecae95d1135cd9a1447b33f3842ee0'


def main(out, origin):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU')
    manifest = origin/'manifest.sha256'
    check(sha(manifest) == PARENT and (origin/'exit').read_text().strip() == '1', 'origin')
    pins = {k: v for v, k in (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
    check(all(sha(origin/k) == h for k, h in pins.items()), 'sealed parent')
    check(sha(out/'protocol.md') == pins['protocol.md'], 'unchanged protocol')
    joint = archive('C4', 'safety', 's67c4fit1', 'index.json')
    feat = archive('C2', 'local', 's67c2feat1', 'index.json')
    geometry = archive('C2', 'local', 's67c2geo3', 'index.json')
    keys = [i for i, rec in geometry[1].items() if rec['split'] == 'dev']
    params = read(joint[0], 'fitted.npz', joint[1]['model'])
    w = {k.split('__')[1]: v for k, v in params.items() if k.startswith('joint__')}
    receipt = json.loads((origin/'predictions.json').read_bytes())
    choices = json.loads((origin/'reviews.sha.json').read_bytes())
    check(set(keys) == set(receipt) and len(receipt) == 23 and
          all(pins[i+'.json'] == h for i, h in receipt.items()) and
          choices['review.json'] == pins['review.json'], 'prior commitments')
    for k in [i+'.json' for i in keys]+['predictions.json', 'review.json', 'reviews.sha.json']:
        with (out/k).open('xb') as f:
            f.write((origin/k).read_bytes())
        check(sha(out/k) == pins[k], 'restore')
    dump(out/'parent.json', dict(run=origin.name, manifest=PARENT))
    print('23 nominations and all summary choices restored', flush=True)
    store = {i: inputs(i, feat, geometry, params, w) for i in keys}
    sizes = set()
    for i in keys:
        with np.load(geometry[0]/(i+'.eval.npz'), allow_pickle=False) as f:
            sizes.add(f['hist'][0].nbytes)
    check(len(sizes) == 1, 'histogram dtype')
    evaluate(out, keys, geometry, store, receipt, sizes.pop())
    for k in ('outcomes.json', 'risk.json'):
        check(sha(out/k) == pins[k], 'unchanged per-candidate score '+k)
    print('per-candidate outcomes verified byte for byte', flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
