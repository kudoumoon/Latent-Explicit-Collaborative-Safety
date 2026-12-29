"""Render all C2b permit gates from the three signed private arrays, with no labels."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def export(folder, file):
    stamp = json.loads(Path(__file__).with_name('c68eval2.receipt.json').read_bytes())
    for key in ('options.npz', 'alternative.npz', 'replies.npz'):
        if sha256((folder/key).read_bytes()).hexdigest() != stamp['files'][key]:
            raise ValueError(key)
    with np.load(folder/'options.npz', allow_pickle=False) as a, \
            np.load(folder/'alternative.npz', allow_pickle=False) as b, \
            np.load(folder/'replies.npz', allow_pickle=False) as r:
        center = r['center']
        idx = np.where(center[0] >= 0)
        w = csv.writer(file, lineterminator='\n')
        w.writerow('model history side prefix p source count center refuted post q next_count'.split())
        for m in sorted(stamp['models']):
            data = [a[m+'__gate__p'], a[m+'__gate__source'], r[m][1], center[1], center[2],
                    b[m+'__buy__post'], b[m+'__buy__q'], r['again__'+m][1]]
            for values in zip(*idx, *(x[idx] for x in data)):
                w.writerow([m, *map(int, values)])


if __name__ == '__main__':
    export(Path(sys.argv[1]), sys.stdout)
