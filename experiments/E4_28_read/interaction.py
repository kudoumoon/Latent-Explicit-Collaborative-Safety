"""Post-hoc matched change in output probability. Reuses only archived predictions."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def audit(path):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != 'f4e70541374ec5e506114f629a2bc97ba3a5c7fd1a0d1d74b02ba45546fc978f':
        raise ValueError('E4.28 A prediction checksum')
    records = list(map(json.loads, raw.splitlines()))
    diffs = {}
    out = {}
    for arm in sorted({r['arm'] for r in records}):
        rows = [r for r in records if r['arm'] == arm]
        if [r['seed'] for r in rows] != list(range(40201, 40213)):
            raise ValueError('layout order')
        p = np.array([r['prob'] for r in rows])
        delta = p[:, 1:] - p[:, :1]
        match = delta[:, [0, 1], [0, 1]]
        reverse = delta[:, [0, 1], [1, 0]]
        diffs[arm] = match - reverse
        out[arm] = dict(match=match.mean(), opposite=reverse.mean(), effect=diffs[arm].mean(),
                        positive=int((diffs[arm] > 0).sum()), contrasts=diffs[arm].tolist())
    pair = diffs['early']-diffs['late']
    layout = pair.mean(1)
    draws = np.random.default_rng(428).integers(12, size=(10000, 12))
    out['paired'] = dict(per_layout=layout.tolist(), effect=layout.mean(),
                         positive=int((pair > 0).sum()), positive_layouts=int((layout > 0).sum()),
                         ci=np.percentile(layout[draws].mean(1), [2.5, 97.5]).tolist())
    return out


if __name__ == '__main__':
    print(json.dumps(audit(sys.argv[1]), allow_nan=False, indent=2))
