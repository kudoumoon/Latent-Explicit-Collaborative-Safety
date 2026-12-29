"""Score-free feature extraction and cross-modal identity checks."""
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .admit import verify_pilot
from .content import describe_all, site_info
from .fit import ledger
from .physical import verify_input
from .prepare import save, sha
from wms.safemove import require


def state(path, i, meta_hash, source_id):
    p = path/(i+'.json')
    require(sha(p) == meta_hash, 'feature metadata')
    m = json.loads(p.read_bytes())
    require(m['index'] == i and m['source'] == source_id and m['slots'] == 13
            and m['frame_ids'] == list(range(0, 49, 4)), 'native source')
    binary = path/(i+'.pt')
    require(binary.stat().st_size == m['bytes'], 'byte count')
    blob = binary.read_bytes()
    import hashlib
    require(hashlib.sha256(blob).hexdigest() == m['sha'], 'tensor checksum')
    x = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True)
    require(set(x) == {'H', 'Z'} and x['H'].shape == (13, 30, 52, 2048)
            and x['Z'].shape == (13, 30, 52, 32), 'feature sizes')
    return x


def summarize(x, template, sites):
    d = site_info(sites)
    addr = np.concatenate([np.log1p(d['count']), d['missing'], d['center'], d['second'],
                           np.log1p(d['tiles'])])
    part = dict(address=addr, overlap=d['overlap'])
    for k in ('H', 'Z', 'template'):
        t = template if k == 'template' else x[k]
        for name, y in describe_all(t, sites).items():
            if k != 'template' or name in ('local', 'side'):
                part[k+'_'+name] = y
    return part


def main(prep, pilotprep, pilot, full, out, *geos):
    torch.set_num_threads(1)
    inputs = verify_input(prep)
    admission = verify_pilot(prep, pilotprep, pilot)
    require((full/'exit').read_text().strip() == '0', 'remaining capture')
    gate = json.loads((full/'admission.json').read_bytes())
    require(all(gate[k] == v for k, v in admission.items()), 'pilot gate')
    files = ledger(geos, inputs['geo'])
    source = json.loads((prep/'vision/index.json').read_bytes())
    full_index = json.loads((full/'done.json').read_bytes())
    require(full_index['input'] == inputs['vision'] and full_index['start'] == 1
            and full_index['end'] == 321 and set(full_index['records']) == set(files)-{'000'},
            'whole remaining series')
    first = state(pilot, '000', sha(pilot/'000.json'), source['000'])
    records = {}
    for i in sorted(files):
        x = first if i == '000' else state(full, i, full_index['records'][i], source[i])
        with np.load(files[i], allow_pickle=False) as p:
            data = summarize(x, first['H'], p['sites'])
        require(all(np.isfinite(v).all() for v in data.values()), 'readout')
        dest = out/(i+'.npz')
        with dest.open('xb') as f:
            np.savez(f, **data)
        records[i] = sha(dest)
        print('extracted', i, flush=True)
    save(out/'done.json', dict(source=inputs['vision'], geo=inputs['geo'],
                              sites=[sha(d/'done.json') for d in geos],
                              capture=[sha(d/'done.json') for d in (pilot, full)],
                              records=records))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
