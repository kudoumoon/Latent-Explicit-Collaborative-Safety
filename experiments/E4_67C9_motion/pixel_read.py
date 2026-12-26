"""Query-time RGB controls, using the addresses already assigned to H and Z."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from . import pixel
from .content import site_info
from .fit import ledger
from .physical import verify_input
from .prepare import sha, save
from .support import valid_sources


VARIANTS = ('raw', 'motion', 'last')
READS = ('local', 'global', 'shift')


def extract(rgb, sites, sources):
    images = pixel.features(rgb)
    images['last'] = np.broadcast_to(images['raw'][-1:], images['raw'].shape)
    out = {}
    require(set(images) == set(VARIANTS), 'control identity')
    for field, values in images.items():
        n = 24 if field == 'motion' else 432
        require(values.shape == (13, 30, 52, n) and values.dtype == np.float64
                and np.isfinite(values).all(), 'pixel statistics')
        whole = pixel.pool(values, sites)
        single = [pixel.pool(values, part) for part in sources]
        for key in READS:
            part = np.asarray([v[key] for v in single], dtype=np.float64).reshape(len(sources), 3*n)
            require(whole[key].shape == (3*n,) and np.isfinite(whole[key]).all()
                    and np.isfinite(part).all(), 'pool')
            out['B_'+field+'_'+key] = whole[key]
            out['C_'+field+'_'+key] = part
    d = site_info(sites)
    out['address'] = np.concatenate([np.log1p(d['count']), d['missing'], d['center'],
                                     d['second'], np.log1p(d['tiles'])])
    return out


def main(prep, support, out, *folders):
    info = verify_input(prep)
    vision = json.loads((prep/'vision/index.json').read_bytes())
    support_meta = json.loads((support/'done.json').read_bytes())
    require(len(folders) == 6 and (support/'exit').read_text().strip() == '0'
            and support_meta['source'] == info
            and support_meta['tracks'] == [sha(p/'done.json') for p in folders[3:]], 'support')
    geo, tracks = [ledger(parts, info['geo']) for parts in (folders[:3], folders[3:])]
    records = {}
    for i in sorted(geo):
        p = prep/'vision'/(i+'.npz')
        require(sha(p) == vision[i], 'observation identity')
        with np.load(p, allow_pickle=False) as x, np.load(
                geo[i], allow_pickle=False) as g, np.load(tracks[i], allow_pickle=False) as tr:
            keep = valid_sources(tr)
            outputs = extract(x['rgb'], g['sites'], tr['sites'][keep])
        dest = out/(i+'.npz')
        with dest.open('xb') as f:
            np.savez(f, keep=keep, **outputs)
        records[i] = sha(dest)
        print('pixel read', i, flush=True)
    save(out/'done.json', dict(source=info['vision'], inputs=[sha(p/'done.json')
                               for p in (prep, support, *folders)], records=records))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
