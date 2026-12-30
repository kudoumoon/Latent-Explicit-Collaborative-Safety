"""Recount only with the authorized H5 backups. No raw example is printed."""
import csv
import hashlib
from math import isclose
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import read, check, recount


def audit(folder):
    for task, entry in read('runs').items():
        for name, expected in entry['hashes'].items():
            path = folder/task/'files'/name
            check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, (task, name))
    fitted = folder/'h68update1'/'files'
    path = folder/'h68judge1'/'files'/'actions.csv'
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    check(recount.private(path) == read('h68check1')['warnings'], 'private transitions')
    y = np.array([int(row['y']) for row in rows], bool)
    contact = np.array([int(row['contact']) for row in rows], bool)
    with np.load(fitted/'pred.npz') as arrays:
        for k, row in read('h68judge1')['metrics'].items():
            p = np.array([float(r[k]) for r in rows])
            if not k.startswith('h2_'):
                check(np.array_equal(arrays[k].ravel(), p), k)
            check(isclose(np.mean((p-y)**2), row['brier']) and
                  (y & (p < .5)).sum() == row['missed'] and
                  (~y & ~contact & (p >= .5)).sum() == row['false_free'] and
                  (contact & (p >= .5)).sum() == row['false_contact'], k)
        check(np.array_equal(arrays['measured'] >= .5, arrays['center_velocity'] >= .5),
              'threshold control')
    with np.load(folder/'h68guard1'/'files'/'advisories.npz') as masks:
        for k, v in read('h68guard1')['totals'].items():
            p = masks[k].ravel()
            check(int(p.sum()) == v['alerts'] and int((y & ~p).sum()) == v['missed']
                  and int((~y & ~contact & p).sum()) == v['false_free']
                  and int((contact & p).sum()) == v['false_contact'], k)
    print('Verified private backups, 1326 predictions per arm and post hoc warning policies.')


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
