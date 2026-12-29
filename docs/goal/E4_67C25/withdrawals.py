"""Extract all main-seed CF binary alarm withdrawals, with the sealed address order."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.special import expit


def extract(folder):
    receipt = Path(__file__).with_name('c25pairs1.receipt.json')
    pin = json.loads(receipt.read_bytes())['private']
    path = folder/'private.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError('unexpected CF evaluation archive')
    with np.load(path, allow_pickle=False) as f:
        keys = ('risk__early', 'after__early', 'label', 'first__early', 'ids', 'idx__early',
                'proof', 'v3', 'queue__early')
        raw = {k: f[k] for k in keys}
    r, after, y = (raw[k] for k in keys[:3])
    withdrawn = np.isin(y, ['BLOCK', 'FREE']) & ~raw['first__early'] & (r >= 0) & (after < 0)
    records = []
    for i, j in np.argwhere(withdrawn):
        pos = raw['idx__early'][i, j]
        records.append(dict(history=int(i), column=int(j), label=str(y[i, j]),
                            v3=str(raw['v3'][i, j]), in_queue=bool(raw['queue__early'][i, j]),
                            before=float(expit(r[i, j])), after=float(expit(after[i, j])),
                            ids=raw['ids'][i, pos].tolist(),
                            offline_hits=raw['proof'][i, j, pos].tolist()))
    return dict(private=pin, rows=records)


if __name__ == '__main__':
    print(json.dumps(extract(Path(sys.argv[1])), indent=2, sort_keys=True, allow_nan=False))
