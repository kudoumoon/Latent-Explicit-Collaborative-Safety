"""M46 supplemental count. Usage: python check_relocations.py /path/to/m68combined1/run_directory"""
from pathlib import Path
from hashlib import sha256
import sys

import numpy as np

from check_reference import data, require


def verify(folder):
    path = folder/'cases.npz'
    require(sha256(path.read_bytes()).hexdigest() == data('combined1')['files']['cases.npz'],
            'inference array')
    with np.load(path) as f:
        for mode in ('mirror', 'learned', 'rankone'):
            for suffix in ('geo', 'wrong', 'ties'):
                a, b = ['hy_'+mode+'_'+s for s in ('post', suffix)]
                x, y = f[a+'_rows'], f[b+'_rows']
                require(np.array_equal(x[:, :4], y[:, :4]), 'same queries')
                changed = x[:, 4] != y[:, 4]
                sites = np.unique(x[changed][:, [0, 2]], axis=0)
                print(mode, suffix, 'rows, distinct history-sites, scores, nominations, alerts',
                      int(changed.sum()), len(sites),
                      *(int((f[a+s] != f[b+s]).sum()) for s in ('_risk', '_pick', '')))


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
