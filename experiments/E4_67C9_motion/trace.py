"""Reconstruct physical source assignments without labels or HY interaction."""
import json
from pathlib import Path
import sys
import numpy as np

from wms.safemove import require
from .physical import verify_input
from .prepare import save, sha
from .tracks import features, aggregate


def extract(prep, original, out):
    info = verify_input(prep)
    require((original/'exit').read_text().strip() == '0', 'original feature failed')
    metadata = json.loads((original/'done.json').read_bytes())
    require(metadata['source'] == info['geo'], 'input identity')
    source = json.loads((prep/'geo/index.json').read_bytes())
    records = {}
    for i, pin in metadata['records'].items():
        ref = original/(i+'.npz')
        raw = prep/'geo'/(i+'.npz')
        require(sha(ref) == pin and sha(raw) == source[i], 'source mismatch')
        with np.load(raw, allow_pickle=False) as f:
            data = features(**dict(f))
        with np.load(ref, allow_pickle=False) as fixed:
            for k, v in aggregate(data).items():
                require(np.array_equal(fixed[k], v, equal_nan=True), 'aggregation drift '+k)
            require((data['sites'].sum(axis=0) <= fixed['sites']).all(), 'site ownership')
        path = out/(i+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f, **data)
        records[i] = sha(path)
        print('tracked', i, len(data['sites']), flush=True)
    save(out/'done.json', dict(source=info['geo'], physical=sha(original/'done.json'),
                               records=records))


if __name__ == '__main__':
    extract(*map(Path, sys.argv[1:]))
