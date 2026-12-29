"""Same motion sources for physics, hidden states, VAE and address controls."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from wms.safemove import require
from .admit import verify_pilot
from .content import describe_all, site_info
from .extract import state
from .fit import ledger
from .physical import verify_input
from .prepare import save, sha
from .support import valid_sources


WIDTH = dict(address=65, H_local=6144, H_shift=6144, H_global=6144,
             template_local=6144, Z_local=96)


def row(x, template, sites):
    addr = site_info(sites)
    h, z = describe_all(x['H'], sites), describe_all(x['Z'], sites)
    return dict(address=np.concatenate(
        [np.log1p(addr['count']), addr['missing'], addr['center'],
         addr['second'], np.log1p(addr['tiles'])]),
        H_local=h['local'], H_shift=h['shift'], H_global=h['global'],
        template_local=describe_all(template, sites)['local'], Z_local=z['local'])


def inputs(prep, pilotprep, pilot, full, support, tracks):
    info = verify_input(prep)
    gate = verify_pilot(prep, pilotprep, pilot)
    for folder in (full, support):
        require((folder/'exit').read_text().strip() == '0', 'capture or support failure')
    admission = json.loads((full/'admission.json').read_bytes())
    require(all(admission[k] == v for k, v in gate.items()), 'engineering gate')
    files = ledger(tracks, info['geo'])
    receipt = json.loads((support/'done.json').read_bytes())
    require(receipt['source'] == info and receipt['tracks'] == [sha(p/'done.json') for p in tracks],
            'source coverage mismatch')
    manifest = json.loads((full/'done.json').read_bytes())
    require(manifest['input'] == info['vision'] and (manifest['start'], manifest['end']) == (1, 321)
            and set(manifest['records']) == set(files)-{'000'}, 'capture alignment')
    vision = json.loads((prep/'vision/index.json').read_bytes())
    return info, files, vision, manifest['records']


def encode(x, template, sites):
    rows = [row(x, template, w) for w in sites]
    features = {k: np.asarray([v[k] for v in rows], dtype=np.float64).reshape(len(rows), n)
                for k, n in WIDTH.items()}
    require(all(np.isfinite(v).all() for v in features.values()), 'nonfinite content')
    if len(rows) > 1:
        require(not np.any(np.ptp(features['H_global'], axis=0)), 'global varies across tracks')
    return features


def main(prep, pilotprep, pilot, full, support, out, *tracks):
    torch.set_num_threads(1)
    info, files, vision, manifest = inputs(prep, pilotprep, pilot, full, support, tracks)
    first = state(pilot, '000', sha(pilot/'000.json'), vision['000'])
    records = {}
    for i in sorted(files):
        x = first if i == '000' else state(full, i, manifest[i], vision[i])
        with np.load(files[i], allow_pickle=False) as tr:
            keep = valid_sources(tr)
            sites = tr['sites'][keep]
        features = encode(x, first['H'], sites)
        path = out/(i+'.npz')
        with path.open('xb') as f:
            np.savez(f, keep=keep, **features)
        records[i] = sha(path)
        print('encoded', i, len(sites), flush=True)
    save(out/'done.json', dict(source=info['vision'], support=sha(support/'done.json'),
                               geo=info['geo'], records=records,
                               capture=[sha(p/'done.json') for p in (pilot, full)]))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
