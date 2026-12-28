"""Score a failed raw run only after verifying the sole denominator assertion repair."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C11_value.intake import dump, digest
from . import raw


def run(out, root, parent, pin):
    raw.check((parent/'exit').read_text().strip() == '1' and
              'ValueError: V11 denominators' in (parent/'log').read_text() and
              digest(parent/'seal.json') == pin, 'failed parent')
    meta = json.loads((parent/'seal.json').read_bytes())
    fix = b"105, 55, 35, 11), 'V11 denominators'"
    old = b"105, 55, 35), 'V11 denominators'"
    source = Path(raw.__file__).read_bytes()
    raw.check(source.count(fix) == 1 and sha256(source.replace(fix, old)).hexdigest() ==
              meta['code'] == '0e5c7992a3c19333e4b1b489d88f87b2ec407542846de41f6845e7a8206249c0',
              'only the denominator tuple may change')
    for key in ('weights', 'predictions'):
        raw.check(digest(parent/(key+'.npz')) == meta[key], 'changed '+key)
    with np.load(parent/'predictions.npz', allow_pickle=False) as f:
        summary, y = raw.score(root/'outputs', dict(f))
    info = dict(seal=pin, predictions=meta['predictions'], weights=meta['weights'],
                private=raw.save(out/'private.npz', y), summary=dump(out/'summary.json', summary),
                control=raw.n.C4, script=digest(__file__), corrected=digest(raw.__file__))
    print('done', dump(out/'done.json', info), flush=True)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:4]), sys.argv[4])
