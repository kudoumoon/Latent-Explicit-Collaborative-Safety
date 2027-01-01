"""Count training-only address availability from three earlier sealed arrays."""
from pathlib import Path
import json
import sys
from hashlib import sha256

import numpy as np


def verified(folder, stamp, name):
    blob = (folder/'done.json').read_bytes()
    if sha256(blob).hexdigest() != stamp or sha256((folder/name).read_bytes()).hexdigest() != json.loads(blob)['files'][name]:
        raise ValueError(name)
    return np.load(folder/name, allow_pickle=False)


def main(site, core, observations):
    v = verified(observations, 'e55a57bc586a4b8acca4e81fa00604963b25b89ca7c0a80db5a9598ef4b4403d',
                 'valid.npy')[:39]
    with verified(site, 'ab7b162755b56ecdeb1a19a40a439448bd43851217f53d9bee6a0f6506913812',
                  'sites.npz') as ref, verified(core, '310774043726aa9140aadae10d016b385692f347fb3b9bc875412641388eb007',
                                                'physical.npz') as data:
        y, fold, comp = [data[k][:39] for k in ('active_block', 'fold', 'component')]
        if not np.array_equal(fold, ref['fold']) or not np.array_equal(comp, ref['component']):
            raise ValueError('alignment')
        p = ref['upper_m'] < -.001
        missing = y & ~p.any(-1)
        print('depth, valid P, invalid P, P without activity:', v.sum(), (p & v[:,None]).sum(),
              (p & ~v[:,None]).sum(), (p.any(-1) & ~y).sum())
        print('no qualifying address', list(zip(*np.where(missing))))
        for i in range(4):
            for split, keep in [('train', fold != i), ('validation', fold == i)]:
                print(i, split, keep.sum(), y[keep].sum(), missing[keep].sum(),
                      np.unique(comp[keep & missing.any(-1)]).tolist())
        print('active, free, contact original', y[:,0].sum(), (~data['y'][:39,0] & ~data['contact'][:39,0]).sum(),
              data['contact'][:39,0].sum())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
