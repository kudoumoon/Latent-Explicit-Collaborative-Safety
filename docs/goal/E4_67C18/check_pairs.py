"""Read-only E1/H receipt check for the error overlap reported by reviewers."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from verify import ROOT, check, public


def checked(path, sha):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == sha, str(path))
    return raw


def receipt(path, key):
    with (ROOT/key/'runs.csv').open() as f:
        entry, = csv.DictReader(f)
    folder = path/entry['run']
    return folder, json.loads(checked(folder/'done.json', entry['evidence_sha256']))


def inspect(path):
    z = public()
    panel, e = receipt(path, 'E1')
    run, h = receipt(path, 'H')
    check(h['panel'] == hashlib.sha256((panel/'done.json').read_bytes()).hexdigest(), 'link')
    labels = json.loads(checked(panel/'truth.json', e['truth']))
    y = np.asarray([x['y'] for x in labels])
    with np.load(io.BytesIO(checked(run/'decisions.npz', h['decisions'])), allow_pickle=False) as d:
        base, stale, fresh = d['base'], d['stale'], d['refreshed']
    truth = np.where(y == 'PENETRATION', 'REJECT', 'PASS')
    old_wrong = (stale != 'UNKNOWN') & (stale != truth)
    missed = (base == 'PASS') & (truth == 'REJECT')
    check(y.shape == (108, 2, 3) and old_wrong.sum() == 57
          and (base[old_wrong] == truth[old_wrong]).all(), 'stale errors')
    check(missed.sum() == 13 and (stale[missed] == 'REJECT').all(), 'V3 errors')
    distribution = missed.reshape(12, -1).sum(1)
    check(distribution.tolist() == [6, 0, 6, 0, 0, 0, 0, 0, 0, 1, 0, 0], 'layouts')
    with np.load(io.BytesIO(checked(run/'requests.npz', h['requests'])), allow_pickle=False) as f:
        check(np.array_equal(stale, f['old']), 'old beliefs')
        for tag, obj in z['H']['rows'].items():
            w = f[tag]
            total = obj['total']
            check(np.isclose(w.sum(), int(tag.split('_')[-1])), 'budget')
            for name, mask in [('v3_fixes', missed & (fresh == 'REJECT')),
                               ('recovered', old_wrong & (fresh == 'PASS')),
                               ('fixes', old_wrong & (fresh == 'REJECT')),
                               ('solved', (stale == 'UNKNOWN') & (fresh != 'UNKNOWN'))]:
                check(np.isclose(w @ mask.sum((1, 2)), total[name], atol=1e-10, rtol=0), tag)
        residual = np.argwhere(missed & (f['H_54'][:, None, None] == 0))
        check(residual.tolist() == [[0, 1, 2], [86, 0, 2]], 'remaining')
    print('Verified 57 old errors, 13 V3 misses, no overlap and 40 weighted comparisons.')


if __name__ == '__main__':
    inspect(Path(sys.argv[1]))
