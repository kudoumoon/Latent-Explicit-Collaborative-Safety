"""Independently decode one training history while the full panel is prepared."""
from pathlib import Path
import sys

import numpy as np

from .prepare import save, sha
from wms.smb import Development


def main(root, out):
    d = Development(root, split='train')
    rows = list(d.roster('counterfactual'))
    np.random.default_rng(90453).shuffle(rows)
    x = d.read('counterfactual', rows[0]['trial'], depth=True)
    folder = out/'vision'
    folder.mkdir()
    with (folder/'000.npz').open('xb') as f:
        np.savez(f, K_rgb=x['K_rgb'], camera_cv=x['camera_cv'], t_s=x['t_s'], rgb=x['rgb'])
    save(folder/'index.json', {'000': sha(folder/'000.npz')})
    save(out/'private.json', dict(trial=rows[0]['trial'], split=d.split))
    save(out/'done.json', dict(vision=sha(folder/'index.json'), mapping=sha(out/'private.json')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
